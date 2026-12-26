"""Runs the real C++ controller and the simulated cell on a virtual clock (see src/engine_api.cpp)."""

import ctypes as C
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "sim" / "cell.xml"
FROM_START, ALIGNED, BLENDED = 0, 1, 2
HOLD, TRACK, STOPPED = 0, 1, 2


class Status(C.Structure):
    _fields_ = [
        ("time", C.c_double), ("q", C.c_double * 7), ("dq", C.c_double * 7),
        ("tcp", C.c_double * 3), ("tcp_vel", C.c_double * 3),
        ("cmd_pos", C.c_double * 3), ("cmd_vel", C.c_double * 3),
        ("grip", C.c_double), ("part", C.c_double * 3), ("belt_speed", C.c_double),
        ("peak_accel", C.c_double), ("rms_jerk", C.c_double),
        ("mode", C.c_int), ("last_chunk", C.c_int), ("in_bin", C.c_int), ("held_ms", C.c_int), ("rejected", C.c_int),
    ]  # fmt: skip


def _load() -> C.CDLL:
    lib = C.CDLL(str(ROOT / "build" / "libtendon_sim.so"))
    lib.tendon_create.restype = C.c_void_p
    lib.tendon_create.argtypes = [C.c_char_p, C.c_int]
    lib.tendon_error.restype = C.c_char_p
    d, i, p = C.c_double, C.c_int, C.c_void_p
    for name, args in {
        "destroy": [], "reset": [d, d, d], "link": [d, d, d, C.c_uint], "send": [C.c_char_p, i],
        "stop": [], "resume": [], "step": [i], "status": [C.POINTER(Status)],
        "qpos": [C.POINTER(d), i],
    }.items():  # fmt: skip
        getattr(lib, f"tendon_{name}").argtypes = [p, *args]
    return lib


class Engine:
    _lib = None

    def __init__(self, mode: int = BLENDED, scene: Path = SCENE):
        Engine._lib = Engine._lib or _load()
        self._h = self._lib.tendon_create(str(scene).encode(), mode)
        if not self._h:
            raise RuntimeError(self._lib.tendon_error().decode())
        self._qpos = np.zeros(64)

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.tendon_destroy(self._h)

    def reset(self, part_x: float, part_y: float, belt_speed: float) -> None:
        self._lib.tendon_reset(self._h, part_x, part_y, belt_speed)

    def link(self, delay_ms: float = 0, jitter_ms: float = 0, loss: float = 0, seed: int = 0):
        self._lib.tendon_link(self._h, delay_ms, jitter_ms, loss, seed)

    def send(self, data: bytes) -> None:
        self._lib.tendon_send(self._h, data, len(data))

    def step(self, ms: int) -> None:
        self._lib.tendon_step(self._h, ms)

    def stop(self) -> None:
        self._lib.tendon_stop(self._h)

    def resume(self) -> None:
        self._lib.tendon_resume(self._h)

    def status(self) -> Status:
        s = Status()
        self._lib.tendon_status(self._h, C.byref(s))
        return s

    def qpos(self) -> np.ndarray:
        n = self._lib.tendon_qpos(self._h, self._qpos.ctypes.data_as(C.POINTER(C.c_double)), 64)
        return self._qpos[:n].copy()
