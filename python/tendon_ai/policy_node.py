"""The live AI side: receives the robot's state over UDP, looks at the camera, sends plans back.

    python -m tendon_ai.policy_node --robot 127.0.0.1:7001 --seconds 30

--slow adds waiting time before each plan is sent, to act like a bigger model or a longer network."""

import argparse
import collections
import json
import socket
import time

import numpy as np

from . import protocol
from .camera import Camera
from .intent import Sender
from .policy import DT, FRAME_GAP, Policy


class Robot:
    """The newest state and scene the robot reported, plus a short history of scenes."""

    def __init__(self, address):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.5)
        self.address = address
        self.state = None
        self.receipts = {}  # plan number -> robot time of the first state that reports it
        self.scenes = collections.deque(maxlen=32)
        self.send(protocol.encode_command(0, protocol.HELLO))  # replies come back to this socket

    def send(self, data: bytes) -> None:
        self.sock.sendto(data, self.address)

    def update(self) -> bool:
        """Waits for news, then takes everything that is already here. False if the robot is silent."""
        try:
            data = self.sock.recv(2048)
        except TimeoutError:
            return False
        self.sock.setblocking(False)
        try:
            while True:
                message = protocol.decode(data)
                if isinstance(message, protocol.State):
                    self.state = message
                    self.receipts.setdefault(message.last_chunk, message.time_ns / 1e9)
                elif isinstance(message, protocol.SimMirror):
                    self.scenes.append(message)
                data = self.sock.recv(2048)
        except BlockingIOError:
            self.sock.settimeout(0.5)
        return True

    def ready(self) -> bool:
        return bool(self.state and self.scenes and self.scenes[-1].time_ns == self.state.time_ns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default="127.0.0.1:7001")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--slow", type=float, default=0, help="extra milliseconds per plan")
    p.add_argument("--lead", type=float, default=None, help="fixed lead in ms (default: measured)")
    args = p.parse_args()
    host, port = args.robot.rsplit(":", 1)
    policy, camera = Policy(), Camera()
    robot, sender = Robot((host, int(port))), Sender(lead=0.2)
    delays = collections.deque(maxlen=50)
    think, sent_at, tail = [], {}, []
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        if not robot.update():
            robot.send(protocol.encode_command(0, protocol.HELLO))
            continue
        if not robot.ready():
            continue
        s, scene = robot.state, robot.scenes[-1]
        now = s.time_ns / 1e9
        # Camera frame to "robot has the plan", measured entirely on the robot's clock.
        for seq, arrived in robot.receipts.items():
            if seq in sent_at:
                delays.append(arrived - sent_at.pop(seq))
                tail.append(delays[-1])
        robot.receipts = {s.last_chunk: robot.receipts.get(s.last_chunk, now)}
        if args.lead is not None:
            sender.lead = args.lead / 1000
        elif len(delays) >= 5:
            sender.lead = float(np.clip(np.percentile(delays, 95) + 0.02, 0.05, 0.4))
        started = time.perf_counter()
        older = min(robot.scenes, key=lambda m: abs(m.time_ns / 1e9 - (now - FRAME_GAP)))
        intent = sender.intent(now, s.cmd_pos, s.cmd_vel, s.last_chunk)
        images = camera.shoot(scene.qpos).copy(), camera.shoot(older.qpos).copy()
        plan = policy.plan(*images, intent, s.grip)
        think.append(time.perf_counter() - started)
        time.sleep(args.slow / 1000)
        robot.send(sender.pack(now, DT, plan))
        sent_at[sender.seq] = now
    if not think:
        raise SystemExit("no answer from the robot: is robot_node running?")
    ms = lambda v, q: round(float(np.percentile(v, q)) * 1000, 1)
    print(json.dumps({
        "plans": len(think), "think_ms": {"p50": ms(think, 50), "p99": ms(think, 99)},
        "frame_to_robot_ms": {"p50": ms(tail, 50), "p99": ms(tail, 99)} if tail else None,
        "final_lead_ms": round(sender.lead * 1000),
    }))  # fmt: skip


if __name__ == "__main__":
    main()
