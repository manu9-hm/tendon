# Tendon

An AI model thinks in tenths of a second, and never the same amount twice. A robot arm needs a new
command every thousandth of a second, always. Tendon is the C++ layer between the two.

![The same policy and the same 200 ms delay. Left: plans played on arrival, no part picked. Right: Tendon, three of three.](docs/demo.gif)

*Same AI, same parts, same 200 ms delay. Only the way the plans are played is different.*

**Stack:** C++20, Python, ROS 2, MuJoCo, PyTorch, ONNX Runtime, Eigen, UDP sockets, GoogleTest, GitHub Actions.

The demo task: a Franka Panda arm picks parts off a moving conveyor. A small neural network watches a
camera and sends short plans over the network. A C++ controller turns them into motor torques 1,000
times a second. Everything is simulated, but it is not a replay: the arm is driven by torques, and the
network only sees pictures.

## Results

### Late plans

Parts picked, out of 100 the network never saw in training:

| Delay | Play on arrival | Match by time | Tendon |
|---|---|---|---|
| none | 100 | 100 | 100 |
| 50 ms | 0 | 100 | 100 |
| 100 ms | 1 | 100 | 100 |
| 200 ms | 9 | 78 | 100 |
| 300 ms | 4 | 57 | 100 |
| 400 ms | 13 | 2 | 100 |
| 100 to 200 ms, 40% of packets lost | 13 | 98 | 99 |

- **Play on arrival** starts each plan from its first waypoint when it comes in. The arm is always one
  delay behind the belt.
- **Match by time** joins a late plan part-way through. That is enough up to about 100 ms.
- **Tendon** also has the AI plan from where the arm *will be* when the plan takes over. The robot holds
  the plan and switches at exactly that moment. [How it works](docs/DESIGN.md)

### Keeping 1,000 steps a second

60,000 steps per row, with every CPU core kept busy by other programs:

| Version | Steps per second | Deadlines missed | Late by, 99.9% of steps under |
|---|---|---|---|
| Sleep 1 ms each time, mutex | 884 | drifts | drifts |
| + sleep until a fixed time | 1,000 | 1,377 | 5.9 ms |
| + lock-free hand-off | 1,000 | 2,036 | 7.1 ms |
| + real-time priority, locked memory | 1,000 | **0** | **0.07 ms** |

The lock-free hand-off made no measurable difference here; the rows with and without it differ by noise.
It stays because it removes the case where the control loop waits for a paused thread. Real-time priority
is what fixes the timing. A step takes about 0.02 ms of work.

### The whole system live

Real sockets, threads and time, three minutes each, both programs on one two-core machine:

| Extra thinking time per plan | Camera frame to robot | Parts picked |
|---|---|---|
| none | 20 ms | 40 of 41 |
| 150 ms | 180 ms | 43 of 43 |

### Stopping

| | Time until still, median / worst | Distance, median / worst |
|---|---|---|
| Stop command | 211 / 266 ms | 45 / 60 mm |
| The AI crashes | 0.93 / 1.01 s | 329 / 540 mm |

288 random moments of real work, at 0.5 m/s on average. When the AI goes silent, the arm finishes the
plan it has before it brakes. That rides through network gaps, and it is a setting (`max_plan_age`).

The raw numbers are in [`results/`](results). They come from a virtual machine, so expect yours to differ.

## Run it

Ubuntu 24.04, Python 3.12 or newer:

```bash
sudo apt install libeigen3-dev libgtest-dev ninja-build cmake g++ libegl1 libegl-mesa0
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
scripts/fetch_robot.sh                       # the arm model, 36 MB
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build && python -m pytest
```

Then the robot in one terminal and the AI in another:

```bash
sudo ./build/robot_node --seconds 60         # sudo is only for real-time priority
PYTHONPATH=python python -m tendon_ai.policy_node --seconds 55 --slow 150
```

Repeat the measurements:

```bash
export PYTHONPATH=python
python -m tendon_ai.evaluate --out results/network.json    # about 10 minutes
python -m tendon_ai.safety --out results/safety.json
sudo scripts/bench_loop.sh 60                               # needs stress-ng, 8 minutes
python scripts/record_demo.py 200                           # needs ffmpeg
pip install -r requirements-train.txt && python -m tendon_ai.train    # about 40 minutes, no GPU
```

ROS 2: `scripts/check_ros2.sh` builds [`ros2/tendon_bridge`](ros2/tendon_bridge) and tests it against a
running robot. It publishes `joint_states` and `tool_target`, and offers `stop` and `resume` services that
repeat until the robot confirms.

## Where things are

| | |
|---|---|
| [`src/controller.cpp`](src/controller.cpp) | plan to torque, with every limit on the way |
| [`src/chunk_player.cpp`](src/chunk_player.cpp) | turning late plans into one smooth motion |
| [`src/kinematics.cpp`](src/kinematics.cpp) | forward kinematics, Jacobian and inverse kinematics |
| [`src/protocol.cpp`](src/protocol.cpp) | the wire format ([byte layout](docs/PROTOCOL.md)) |
| [`include/tendon/triple_buffer.hpp`](include/tendon/triple_buffer.hpp) | lock-free hand-off between threads |
| [`apps/robot_node.cpp`](apps/robot_node.cpp) | the live program and its three threads |
| [`python/tendon_ai/intent.py`](python/tendon_ai/intent.py) | working out where the arm will be |
| [`python/tendon_ai/train.py`](python/tendon_ai/train.py) | imitation learning with DAgger |

## Tests

19 C++ tests, also run under AddressSanitizer, UBSan and ThreadSanitizer: every single flipped bit in a
packet is caught, 200,000 random packets never crash the decoder, 180,000 steps of random plans never
break a speed, box or joint limit, and the control step never allocates memory. 11 Python tests check
Python against C++, our kinematics against MuJoCo, and the live program over real UDP.

## Limits

Simulation only: a real camera, lighting and friction would need retraining at least. The gripper always
points straight down, and there is one kind of part. The network protocol has no login or encryption. This
is not certified safety. More in [DESIGN.md](docs/DESIGN.md#known-limits).

## License

MIT. The arm model is downloaded from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0).
