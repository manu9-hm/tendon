"""One pick-and-place attempt on the virtual clock, driven by the teacher or by the policy."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import expert
from .engine import BLENDED, Engine
from .intent import Sender
from .policy import FRAME_GAP

BELT_SPEEDS = (0.06, 0.14)  # m/s
TICK_MS = 100  # plan intervals are multiples of this


@dataclass
class Setup:
    """Everything that varies between episodes. The same seed always gives the same setup."""

    part_x: float
    part_y: float
    belt_speed: float

    @staticmethod
    def random(seed: int) -> "Setup":
        r = np.random.default_rng(seed)
        return Setup(r.uniform(0.49, 0.61), r.uniform(-0.34, -0.22), r.uniform(*BELT_SPEEDS))


@dataclass
class Result:
    success: bool
    seconds: float
    peak_accel: float
    rms_jerk: float
    held_ms: int


def run(engine: Engine, setup: Setup, drive, *, lead=0.0, delay_ms=0.0, jitter_ms=0.0, loss=0.0,
        interval_ms=100, seed=0, camera=None, max_seconds=8.0, on_step=None) -> Result:  # fmt: skip
    """drive(images, intent, status, setup) returns a plan. `images` is (now, FRAME_GAP earlier)."""
    engine.reset(setup.part_x, setup.part_y, setup.belt_speed)
    engine.link(delay_ms, jitter_ms, loss, seed)
    sender = Sender(lead)
    poses = deque(maxlen=round(FRAME_GAP * 1000 / TICK_MS) + 1)
    shots = {}  # pictures already taken, by time
    s = engine.status()
    while s.time < max_seconds and not (s.in_bin and s.tcp[2] > 0.24):
        images = None
        if camera:
            poses.append((s.time, engine.qpos()))
            wanted = poses[-1], poses[0]
            shots = {t: shots[t] if t in shots else camera.shoot(q).copy() for t, q in wanted}
            images = shots[wanted[0][0]], shots[wanted[1][0]]
        intent = sender.intent(s.time, s.cmd_pos, s.cmd_vel, s.last_chunk)
        plan = drive(images, intent, s, setup)
        if on_step:
            on_step(images, intent, s, setup)
        engine.send(sender.pack(s.time, expert.DT, plan))
        for _ in range(interval_ms // TICK_MS - 1):
            engine.step(TICK_MS)
            poses.append((engine.status().time, engine.qpos()))
        engine.step(TICK_MS)
        s = engine.status()
    return Result(bool(s.in_bin), s.time, s.peak_accel, s.rms_jerk, s.held_ms)


def teacher(images, intent, status, setup):
    return expert.plan(intent, status.grip, status.part, setup.belt_speed)


__all__ = ["BELT_SPEEDS", "BLENDED", "Result", "Setup", "run", "teacher"]
