"""The teacher. It is told where the part is, which the policy never is, and writes the plans that the
policy learns to copy from pictures.

`plan` works from any state, not only from states on a good run. That is what makes DAgger possible:
let the half-trained policy drive, and ask the teacher what it should have done instead."""

import numpy as np

DT, HORIZON = 0.05, 16
GRASP_Z, HOVER_Z, CARRY_Z = 0.122, 0.21, 0.27
BIN = np.array([0.27, 0.40])
READY = np.array([0.50, -0.10, 0.30])
HALF_CLOSED = 0.62  # measured opening once the 4 cm part is between the fingers is about 0.5
MAX_SPEED, MAX_ACCEL = 0.65, 3.0


def _limit(v: np.ndarray, top: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v * (top / n) if n > top else v


def decide(p, grip, part, belt_speed, over_bin_open):
    """One decision: (goal position, goal speed, gripper command)."""
    still = np.zeros(3)
    rel = part - p
    in_bin = np.all(np.abs(part[:2] - BIN) < 0.09) and part[2] < 0.2
    held = grip < HALF_CLOSED and np.abs(rel[:2]).max() < 0.03 and abs(rel[2]) < 0.03
    if in_bin and not held or over_bin_open:
        if np.linalg.norm(p[:2] - BIN) < 0.10 and p[2] < CARRY_Z - 0.03:
            return np.array([*BIN, CARRY_Z]), still, 1.0
        return READY, still, 1.0
    if held:
        away = np.linalg.norm(p[:2] - BIN)
        if away < 0.025:
            return np.array([*BIN, CARRY_Z - 0.06]), still, 0.0 if p[2] > CARRY_Z - 0.045 else 1.0
        if p[2] < CARRY_Z - 0.08:  # clear the belt edge first
            return np.array([p[0], part[1], CARRY_Z]), still, 0.0
        return np.array([*BIN, CARRY_Z]), still, 0.0
    if part[2] < 0.10 or part[1] > 0.45:  # lost it
        return READY, still, 1.0
    drift = np.array([0.0, belt_speed, 0.0])
    off = np.hypot(rel[0], rel[1])
    z = GRASP_Z + (HOVER_Z - GRASP_Z) * np.clip((off - 0.008) / 0.03, 0, 1)
    close = off < 0.012 and p[2] < GRASP_Z + 0.008
    if grip < 0.9 and off < 0.02 and p[2] < GRASP_Z + 0.02:
        close = True  # keep closing once started
    return np.array([part[0], part[1], z]), drift, 0.0 if close else 1.0


def plan(intent, grip, part, belt_speed, horizon=HORIZON):
    """Rolls the decisions forward with a simple model of the arm. Returns (horizon, 4) waypoints.

    The first `intent.lead` seconds are already settled: the robot will follow the plan it has. So the
    new plan starts where that one leaves the arm, and the part keeps moving in the meantime."""
    part = np.array(part, float)
    out = np.zeros((horizon, 4))
    released = False
    substeps = 5
    h = DT / substeps
    settled = round(intent.lead / h)
    p, v = intent.at(0)[:3], np.zeros(3)
    for n in range(settled + horizon * substeps):
        if n < settled:
            now = intent.at(n * h)
            p, cmd = now[:3], now[3]
        else:
            if n == settled:
                p, v = intent.start_pos.copy(), intent.start_vel.copy()
            goal, drift, cmd = decide(p, grip, part, belt_speed, released)
            if (n - settled) % substeps == 0:
                out[(n - settled) // substeps] = (*p, cmd)
            err = goal - p
            dist = np.linalg.norm(err)
            want = drift + err * min(7.0, np.sqrt(1.2 * MAX_ACCEL / max(dist, 1e-6)))
            v = v + _limit(_limit(want, MAX_SPEED) - v, MAX_ACCEL * h)
            p = p + v * h
        near = np.abs(part - p).max() < 0.03
        held = grip < HALF_CLOSED and near
        if cmd > 0.5:
            released |= held and np.linalg.norm(p[:2] - BIN) < 0.05
            grip = min(1.0, grip + 5.0 * h)
        else:
            grip = max(0.5 if near else 0.0, grip - 5.0 * h)
        if held and cmd < 0.5:
            part[:2], part[2] = p[:2], max(p[2], 0.12)
        elif part[2] > 0.10 and np.linalg.norm(part[:2] - BIN) < 0.09:
            part[2] = 0.03
        elif part[2] > 0.10:
            part[1] += belt_speed * h
    return out
