"""Measures how delay and packet loss affect the job, for each way of playing plans.

    python -m tendon_ai.evaluate --episodes 100 --out results/network.json

Everything runs on the virtual clock with fixed seeds, so the table is the same every time."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .camera import Camera
from .engine import ALIGNED, BLENDED, FROM_START, Engine
from .episode import Setup, run, teacher
from .policy import Policy

TEST_SEEDS = 1_000_000  # the same held-out seeds as in train.py

# name: (playback mode, does the AI plan ahead for the delay?)
METHODS = {
    "play on arrival": (FROM_START, False),
    "match by time": (ALIGNED, False),
    "tendon": (BLENDED, True),
}


def measure(engine, drive, camera, episodes, delay, jitter, loss, plan_ahead):
    worst = delay + jitter
    results = [
        run(engine, Setup.random(TEST_SEEDS + i), drive, camera=camera, seed=i,
            lead=worst / 1000 if plan_ahead else 0.0, delay_ms=delay, jitter_ms=jitter, loss=loss,
            interval_ms=max(100, int(np.ceil(delay / 100)) * 100))
        for i in range(episodes)
    ]  # fmt: skip
    wins = [r for r in results if r.success]
    return {
        "success": round(len(wins) / episodes, 3),
        "episodes": episodes,
        "seconds": round(float(np.mean([r.seconds for r in wins])), 2) if wins else None,
        "rms_jerk": round(float(np.mean([r.rms_jerk for r in results])), 1),
    }


def one(job):
    """One row of the table. Runs in its own process."""
    name, driver, (delay, jitter, loss), episodes = job
    mode, ahead = METHODS[name]
    if driver == "policy":
        policy, camera = Policy(), Camera()

        def drive(images, intent, status, setup):
            return policy.plan(*images, intent, status.grip)
    else:
        drive, camera = teacher, None
    result = measure(Engine(mode), drive, camera, episodes, delay, jitter, loss, ahead)
    return dict(method=name, driver=driver, delay_ms=delay, jitter_ms=jitter, loss=loss, **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--driver", choices=["policy", "teacher"], default="policy")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    conditions = [(d, 0, 0.0) for d in (0, 50, 100, 200, 300, 400)]
    conditions += [(100, 100, loss) for loss in (0.0, 0.1, 0.2, 0.4)]
    jobs = [(name, args.driver, c, args.episodes) for name in METHODS for c in conditions]
    rows = []
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
