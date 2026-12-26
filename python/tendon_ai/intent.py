"""What the robot is already going to do while the AI is still thinking.

A plan made from the arm's position now is out of date when it arrives, because the arm kept moving.
So the AI remembers the plans it sent and works out where the current one will have taken the arm by
the time the next one starts. The new plan begins exactly there, and the two join without a jump."""

from dataclasses import dataclass, field

import numpy as np

from . import protocol

RECEIPT_WAIT = 0.1  # seconds


@dataclass
class Plan:
    seq: int
    start: float
    dt: float
    actions: np.ndarray

    def at(self, t: float) -> np.ndarray:
        """Waypoint at time t, holding the first or last one outside the plan."""
        s = np.clip((t - self.start) / self.dt, 0, len(self.actions) - 1)
        i = min(int(s), len(self.actions) - 2)
        return self.actions[i] + (s - i) * (self.actions[i + 1] - self.actions[i])


@dataclass
class Intent:
    """The settled motion from the camera frame until the next plan starts, `lead` seconds later."""

    now: float
    lead: float
    pos: np.ndarray  # where the controller is steering the tool now, reported by the robot
    vel: np.ndarray
    plans: list[Plan]  # oldest first

    def __post_init__(self):
        self.pos, self.vel = np.array(self.pos, float), np.array(self.vel, float)
        start = self.at(self.lead)
        self.start_pos, self.start_grip = start[:3], float(start[3] > 0.5)
        if self.lead == 0:
            self.start_vel = self.vel
        else:
            self.start_vel = (self.at(self.lead + 0.01) - self.at(self.lead - 0.01))[:3] / 0.02

    def at(self, t: float) -> np.ndarray:
        """x, y, z, grip at `t` seconds after the camera frame."""
        started = [p for p in self.plans if p.start <= self.now + t + 1e-9]
        if not started:
            return np.array([*self.pos, 1.0])
        out = started[-1].at(self.now + t).copy()
        if self.lead == 0:
            out[:3] = self.pos  # nothing to predict: use what the robot reports
        return out


@dataclass
class Sender:
    """Numbers the plans, remembers them, and notices when one never arrived."""

    lead: float = 0.0
    seq: int = 0
    sent: list[Plan] = field(default_factory=list)

    def intent(self, now: float, pos, vel, last_chunk: int) -> Intent:
        # The robot reports the newest plan it has. A later one that should have started a while ago
        # and still is not reported was lost on the way. The wait covers the report's own trip: without
        # it, a plan that arrives just in time looks lost.
        alive = [p for p in self.sent if p.seq <= last_chunk or p.start + RECEIPT_WAIT > now]
        return Intent(now, self.lead, pos, vel, alive)

    def pack(self, now: float, dt: float, actions: np.ndarray) -> bytes:
        self.seq += 1
        self.sent = [*self.sent[-15:], Plan(self.seq, now + self.lead, dt, np.asarray(actions))]
        return protocol.encode_chunk(
            self.seq, round(now * 1e9), round(self.lead * 1e9), round(dt * 1e9), actions
        )
