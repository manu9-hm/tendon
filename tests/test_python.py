"""Checks the Python side against the C++ side and the simulator. Run from the repo root: pytest"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
os.environ.setdefault("MUJOCO_GL", "egl")  # before anything imports mujoco

from tendon_ai import protocol
from tendon_ai.engine import BLENDED, HOLD, STOPPED, TRACK, Engine
from tendon_ai.episode import Setup, run, teacher
from tendon_ai.intent import Sender

STILL = np.tile([0.5, 0.0, 0.3, 1.0], (16, 1))


@pytest.fixture(scope="module")
def engine():
    return Engine(BLENDED)


def test_cpp_accepts_python_packets_and_rejects_damaged_ones(engine):
    engine.reset(0.55, -0.3, 0.1)
    good = protocol.encode_chunk(7, 0, 0, 50_000_000, STILL)
    engine.send(good)
    engine.step(5)
    assert engine.status().last_chunk == 7 and engine.status().mode == TRACK
    damaged = bytearray(protocol.encode_chunk(8, 1_000_000, 0, 50_000_000, STILL))
    damaged[40] ^= 1
    engine.send(bytes(damaged))
    engine.step(5)
    assert engine.status().last_chunk == 7 and engine.status().rejected == 1


def test_kinematics_match_the_simulator(engine):
    import mujoco

    engine.reset(0.55, -0.3, 0.1)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "sim" / "cell.xml"))
    data = mujoco.MjData(model)
    seen = []
    for k in range(20):
        goal = STILL.copy()
        goal[:, :3] += np.array([0.1 * np.sin(k), 0.3 * np.cos(k), 0.1 * np.sin(2 * k)])
        engine.send(protocol.encode_chunk(k, k * 300_000_000, 0, 50_000_000, goal))
        engine.step(300)
        s = engine.status()
        data.qpos[:] = engine.qpos()
        mujoco.mj_forward(model, data)
        hand = data.body("hand")
        tip = hand.xpos + hand.xmat.reshape(3, 3) @ [0, 0, 0.1034]
        np.testing.assert_allclose(tip, s.tcp, atol=1e-5)
        seen.append(tip)
    assert np.ptp(seen, axis=0).min() > 0.05  # it really moved


def test_robot_stops_when_plans_stop(engine):
    engine.reset(0.55, -0.3, 0.1)
    t = np.arange(16) * 0.05
    plan = np.stack([0.457 + 0 * t, 0.3 * t, 0.364 + 0 * t, 1 + 0 * t], 1)
    engine.send(protocol.encode_chunk(1, 0, 0, 50_000_000, plan))
    engine.step(500)
    assert np.linalg.norm(engine.status().tcp_vel) > 0.2
    engine.step(700)
    s = engine.status()
    assert s.mode == HOLD and np.linalg.norm(s.tcp_vel) < 0.01


def test_stop_command_beats_the_ai(engine):
    engine.reset(0.55, -0.3, 0.1)
    engine.stop()
    engine.send(protocol.encode_chunk(1, 0, 0, 50_000_000, STILL))
    engine.step(500)
    assert engine.status().mode == STOPPED
    assert np.linalg.norm(engine.status().tcp_vel) < 0.01
    engine.resume()


def test_intent_follows_the_plan_that_is_active_at_each_moment():
    sender = Sender(lead=0.2)
    slow, fast = (np.stack([v * np.arange(16) * 0.05, *np.zeros((2, 16)), np.ones(16)], 1)
                  for v in (0.1, 0.5))  # fmt: skip
    sender.pack(0.0, 0.05, slow)  # starts at 0.2
    sender.pack(0.1, 0.05, fast)  # starts at 0.3
    i = sender.intent(0.25, [0, 0, 0], [0, 0, 0], last_chunk=1)
    assert i.at(0)[0] == pytest.approx(0.005)  # still on the slow plan
    assert i.start_pos[0] == pytest.approx(0.075)  # on the fast one by 0.45
    # Plan 2 should start at 0.3. Not reported yet at 0.3: that is normal. Still not at 0.45: lost.
    assert sender.intent(0.3, [0, 0, 0], [0, 0, 0], last_chunk=1).start_pos[0] == pytest.approx(0.1)
    assert sender.intent(0.45, [0, 0, 0], [0, 0, 0], last_chunk=1).start_pos[0] == pytest.approx(0.045)


@pytest.mark.parametrize("delay", [0, 200, 400])
def test_teacher_picks_the_part(engine, delay):
    wins = [run(engine, Setup.random(i), teacher, lead=delay / 1000, delay_ms=delay,
                interval_ms=max(100, delay)).success for i in range(10)]  # fmt: skip
    assert all(wins)


def test_same_seed_gives_the_same_episode(engine):
    a, b = (run(engine, Setup.random(3), teacher, lead=0.2, delay_ms=100, jitter_ms=100, loss=0.2,
                seed=5) for _ in range(2))  # fmt: skip
    assert a == b


@pytest.mark.skipif(not (ROOT / "models/policy.onnx").exists(), reason="policy not trained yet")
def test_policy_picks_the_part_from_pictures(engine):
    from tendon_ai.camera import Camera
    from tendon_ai.policy import Policy

    policy, camera = Policy(), Camera()
    wins = [run(engine, Setup.random(1_000_000 + i), lambda im, it, s, _: policy.plan(*im, it, s.grip),
                lead=0.2, delay_ms=200, interval_ms=200, camera=camera).success
            for i in range(10)]  # fmt: skip
    assert sum(wins) >= 8


def test_live_node_over_udp():
    """The real program with real sockets, threads and time."""
    port = 7391
    node = subprocess.Popen([ROOT / "build/robot_node", "--port", str(port), "--seconds", "4",
                             "--no-rt"], cwd=ROOT, stdout=subprocess.PIPE, text=True)  # fmt: skip
    try:
        node.stdout.readline()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1)
        robot = ("127.0.0.1", port)
        sock.sendto(b"garbage", robot)
        sock.sendto(b"x" * 3000, robot)
        sock.sendto(protocol.encode_command(1, protocol.RESUME), robot)

        def state():
            while not isinstance(m := protocol.decode(sock.recv(2048)), protocol.State):
                pass
            return m

        t = state().time_ns
        sock.sendto(protocol.encode_chunk(5, t, 0, 50_000_000, STILL), robot)
        end = time.monotonic() + 1
        while (s := state()).last_chunk != 5 and time.monotonic() < end:
            pass
        assert s.last_chunk == 5
        sock.sendto(protocol.encode_command(2, protocol.STOP), robot)
        end = time.monotonic() + 1
        while (s := state()).mode != STOPPED and time.monotonic() < end:
            pass
        assert s.mode == STOPPED
        sock.sendto(protocol.encode_command(3, protocol.HELLO), robot)
        for _ in range(20):
            assert state().mode == STOPPED  # only an explicit resume may end a stop
        node.send_signal(signal.SIGTERM)
        report = json.loads(node.communicate(timeout=5)[0].splitlines()[-1])
        assert report["bad_packets"] == 2 and report["packets"] == 4
    finally:
        node.kill()
