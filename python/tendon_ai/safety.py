"""Measures how the arm stops, at random moments of real work.

    python -m tendon_ai.safety --out results/safety.json

stop command: a Stop packet reaches the robot. ai dies: no plan is ever sent again."""

import argparse
import json
from pathlib import Path

import numpy as np

from .engine import Engine
from .episode import Setup, teacher
from .expert import DT
from .intent import Sender

# Not lower: the belt keeps running after a stop and can push the part against the parked fingers, which
# moves them a little. That is the belt, not the arm still stopping.
STILL = 0.05  # m/s


def trial(engine, seed, kind):
    rng = np.random.default_rng(seed)
    setup = Setup.random(seed)
    engine.reset(setup.part_x, setup.part_y, setup.belt_speed)
    sender = Sender(0.1)
    cut = rng.uniform(0.3, 2.6)
    s = engine.status()
    while s.time < cut:
        intent = sender.intent(s.time, s.cmd_pos, s.cmd_vel, s.last_chunk)
        engine.send(sender.pack(s.time, DT, teacher(None, intent, s, setup)))
        engine.step(100)
        s = engine.status()
    if np.linalg.norm(s.tcp_vel) < 0.1:
        return None  # it was hardly moving, so there is nothing to measure
    if kind == "stop command":
        engine.stop()
    speed = np.linalg.norm(s.tcp_vel)
    path, last, ms, still = 0.0, np.array(s.tcp), 0, 0
    while still < 50 and ms < 5000:
        engine.step(1)
        ms += 1
        s = engine.status()
        path += np.linalg.norm(np.array(s.tcp) - last)
        last = np.array(s.tcp)
        still = still + 1 if np.linalg.norm(s.tcp_vel) < STILL else 0
    return ms - 50, path * 1000, speed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=300)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    engine, out = Engine(), {}
    for kind in ("stop command", "ai dies"):
        r = np.array([t for i in range(args.trials) if (t := trial(engine, i, kind))])
        out[kind] = {
            "trials": len(r),
            "mean_speed_m_s": round(float(r[:, 2].mean()), 2),
            "still_after_ms": {"median": round(float(np.median(r[:, 0]))), "worst": int(r[:, 0].max())},
            "travel_mm": {"median": round(float(np.median(r[:, 1])), 1),
                          "worst": round(float(r[:, 1].max()), 1)},
        }  # fmt: skip
    print(json.dumps(out, indent=2))
    if args.out:
        args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
