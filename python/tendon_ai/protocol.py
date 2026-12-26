"""Python side of the wire format. Must match src/protocol.cpp; tests/test_python.py checks that."""

import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC, VERSION = 0x4E444E54, 1
CHUNK, STATE, SIM_MIRROR, COMMAND = 1, 2, 3, 4
STOP, RESUME, HELLO = 1, 2, 3
_HEAD = struct.Struct("<IBBHI")  # magic, version, type, payload length, sequence (then the CRC)


def _pack(kind: int, seq: int, payload: bytes) -> bytes:
    head = _HEAD.pack(MAGIC, VERSION, kind, len(payload), seq & 0xFFFFFFFF)
    return head + struct.pack("<I", zlib.crc32(payload, zlib.crc32(head))) + payload


def encode_chunk(seq: int, obs_ns: int, lead_ns: int, dt_ns: int, actions: np.ndarray) -> bytes:
    """actions: (n, 4) array of x, y, z, grip. Row k is for obs + lead + k * dt."""
    a = np.asarray(actions, "<f4")
    return _pack(CHUNK, seq, struct.pack("<qIIHH", obs_ns, lead_ns, dt_ns, len(a), 0) + a.tobytes())


def encode_command(seq: int, command: int) -> bytes:
    return _pack(COMMAND, seq, struct.pack("<I", command))


@dataclass
class State:
    time_ns: int
    q: np.ndarray
    dq: np.ndarray
    cmd_pos: np.ndarray
    cmd_vel: np.ndarray
    grip: float
    last_chunk: int
    mode: int


@dataclass
class SimMirror:
    time_ns: int
    qpos: np.ndarray


def decode(data: bytes) -> State | SimMirror | None:
    """Returns None for anything damaged or unexpected."""
    if len(data) < 16:
        return None
    magic, version, kind, length, _ = _HEAD.unpack_from(data)
    if magic != MAGIC or version != VERSION or len(data) != 16 + length:
        return None
    if struct.unpack_from("<I", data, 12)[0] != zlib.crc32(data[16:], zlib.crc32(data[:12])):
        return None
    if kind == STATE and length == 100:
        f = np.frombuffer(data, "<f4", 21, 24)
        chunk, mode = struct.unpack_from("<II", data, 108)
        t = struct.unpack_from("<q", data, 16)[0]
        return State(t, f[:7], f[7:14], f[14:17], f[17:20], float(f[20]), chunk, mode)
    if kind == SIM_MIRROR and length >= 12:
        t, n = struct.unpack_from("<qH", data, 16)
        if length == 12 + 4 * n:
            return SimMirror(t, np.frombuffer(data, "<f4", n, 28))
    return None
