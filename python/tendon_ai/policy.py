"""The policy: two camera pictures and the arm's settled motion in, a 0.8 second plan out.

It never sees the part's position or the belt speed. It has to read both from the pictures: the
position from the newer one, the speed from how far the part moved since the older one."""

from pathlib import Path

import numpy as np

from .expert import DT, HORIZON
from .intent import Intent

FRAME_GAP = 0.2  # seconds between the two pictures
MODEL = Path(__file__).resolve().parents[2] / "models" / "policy.onnx"
ARM_FEATURES = 16


def arm_features(intent: Intent, grip: float) -> np.ndarray:
    now = intent.at(0)
    return np.array(
        [*intent.start_pos, *(intent.start_vel * 2), *now[:3], *(intent.start_pos - now[:3]) * 3,
         grip, now[3] - intent.start_grip, intent.start_grip, intent.lead * 2.5],
        np.float32,
    )  # fmt: skip


def to_plan(raw: np.ndarray, intent: Intent) -> np.ndarray:
    """Network output (HORIZON, 4) -> waypoints. Positions are offsets from where the arm will be."""
    out = np.empty((HORIZON, 4), np.float32)
    out[:, :3] = intent.start_pos + raw[:, :3] * 0.2
    out[:, 3] = raw[:, 3] > 0
    return out


class Policy:
    """Runs the exported network with ONNX Runtime, so running it does not need PyTorch."""

    def __init__(self, path: Path = MODEL, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def plan(self, image: np.ndarray, older: np.ndarray, intent: Intent, grip: float) -> np.ndarray:
        inputs = {
            "images": np.stack([image, older])[None],
            "arm": arm_features(intent, grip)[None],
        }
        return to_plan(self.session.run(["plan"], inputs)[0][0], intent)


__all__ = ["DT", "FRAME_GAP", "HORIZON", "MODEL", "Policy", "arm_features", "to_plan"]
