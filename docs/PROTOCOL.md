# Wire protocol

UDP, one message per packet, little-endian. Every packet is under 1,024 bytes, so it is never split on
the way. C++: [`src/protocol.cpp`](../src/protocol.cpp). Python:
[`protocol.py`](../python/tendon_ai/protocol.py). The tests send packets from one to the other.

## Header, 16 bytes

| Offset | Type | Field | |
|---|---|---|---|
| 0 | u32 | magic | `0x4E444E54`, the letters `TNDN` |
| 4 | u8 | version | 1 |
| 5 | u8 | type | 1 plan, 2 state, 3 scene, 4 command |
| 6 | u16 | length | bytes after the header |
| 8 | u32 | sequence | |
| 12 | u32 | CRC-32 | over the whole packet except these four bytes |

## 1. Plan, AI to robot

| Type | Field | |
|---|---|---|
| i64 | obs_time | the robot's clock when the camera frame was taken, in ns. The AI copies it from the state message |
| u32 | lead | ns from `obs_time` to the first waypoint |
| u32 | dt | ns between waypoints, 1 ms to 1 s |
| u16 | count | 2 to 32 |
| u16 | reserved | 0 |
| 4 x f32 x count | waypoints | x, y, z in metres from the robot base, then grip (1 open, 0 closed) |

Waypoint `k` belongs to `obs_time + lead + k * dt`. A typical plan has 16 waypoints and is 292 bytes.

## 2. State, robot to AI, 50 a second

| Type | Field | |
|---|---|---|
| i64 | time | robot clock, ns since it started |
| 7 x f32 | q | joint angles, rad |
| 7 x f32 | dq | joint speeds, rad/s |
| 3 x f32 | cmd_pos | where the controller is steering the tool now |
| 3 x f32 | cmd_vel | and how fast |
| f32 | grip | measured opening, 0 to 1 |
| u32 | last_chunk | sequence number of the newest plan accepted |
| u32 | mode | 0 hold, 1 track, 2 stopped |

`last_chunk` is also the receipt: it tells the AI how long its plans take to arrive, and which were lost.

## 3. Scene, simulation only

i64 time, u16 count, u16 reserved, then `count` f32 joint positions of the whole scene. The AI side draws
its camera picture from this. With a real robot this message does not exist and the camera does.

## 4. Command, to the robot

One u32: 1 stop, 2 resume, 3 hello. Hello only asks for state messages. Any valid packet does the same
for two seconds, for up to four listeners at once.

## What gets rejected

Wrong magic, version, type or length; a bad checksum; NaN or infinite numbers; a `dt` or `count` outside
its range; and, once decoded, plans that are older than one already accepted, from the future, or
completely in the past. The controller limits speed, acceleration and position again afterwards, so a
well-formed packet with a terrible plan is still safe.

There is no encryption or login. CRC-32 catches damage, not an attacker. Keep this on a private network.
