# How it works, and why

## The problem

The model needs a few milliseconds to a few hundred to think, and the network adds more, never the same
amount twice. The motors need a new torque every millisecond, always. So the model does not control the
arm. It sends short plans, and the controller plays them.

That moves the difficulty into one question: **a plan arrives late, so what exactly should the arm do
with it?**

### 1. Play it on arrival

The obvious way. The first waypoint is where the arm was when the picture was taken, so the arm goes
back in time by one delay at every plan. On a belt moving at 10 cm/s with a delay of 200 ms, the gripper
closes 2 cm behind the part.

### 2. Match by time

Give each waypoint a time, and join a late plan part-way through. This removes the lag. It needs both
machines to agree on the time, which is usually solved with clock synchronisation. Tendon avoids that:
the robot stamps each state message with its own clock, the AI copies the stamp into the plan, and the
robot only ever compares its own clock with itself.

There is a second, quieter problem. The plan starts from where the arm was in the picture, but the arm
kept moving on the old plan. The new plan therefore "corrects" something that has already changed. With
more delay these corrections chase each other, and the arm overshoots.

### 3. Plan for the moment it will take over

The AI knows which plans it has sent, so it knows where the arm *will be* at any moment soon. It picks a
start time slightly further ahead than its own delay (`lead`), works out where the arm will be then, and
starts the new plan there. The robot holds the plan until its start time and switches. If everything
goes well the two plans meet exactly. If one was lost or late, a short blend (120 ms, continuous in
position and speed) takes up the difference.

Code: [`intent.py`](../python/tendon_ai/intent.py) on the AI side,
[`chunk_player.cpp`](../src/chunk_player.cpp) on the robot side.

The idea of overlapping action plans comes from research on action chunking (ACT, and later work on
real-time chunking). This project is about the systems side of it: clocks, packets, threads and limits.

## The robot side

```
network thread                        control thread, 1 kHz
  receive UDP                           sleep until the next millisecond
  check and decode   -> triple buffer -> newest plan -> player -> limits -> joint speeds -> torque
                                        simulation step (a real robot goes here)
send thread, 50 Hz   <- triple buffer <- state
```

**The control thread never waits for another thread.** Plans and state cross between threads in a triple
buffer: three slots and one atomic swap. With a mutex, the network thread could be paused by Linux while
holding the lock, and the arm would wait for it. (In the benchmark this made no measurable difference;
real-time priority did. It removes a rare worst case, not an average cost.)

**It never allocates memory.** All matrices have a fixed size. A test replaces `malloc` with a counting
version and fails if the loop calls it.

**It sleeps until a time, not for a time.** Sleeping "for 1 ms" adds the length of the work to every
cycle, so the loop drifts. Sleeping until an absolute deadline does not.

**It asks Linux to go first.** `SCHED_FIFO` runs it before all normal programs, and locked memory means
it never waits for the disk.

## From waypoint to torque

1. The player gives a position and a speed for this millisecond.
2. The controller steers towards it, but at most 0.9 m/s and 6 m/s², and never outside a box that keeps
   the fingers off the belt.
3. Damped least squares turns the tool speed into seven joint speeds. The arm has one joint more than it
   needs, and the spare freedom pulls it back to a comfortable posture.
4. If any joint would be too fast, all are slowed by the same factor, so the path keeps its shape.
5. A spring and damper on each joint gives the torque, as in Franka's own impedance example.

The controller library uses no clock, socket, thread or simulator. Time is an argument. That is why the
live program and the tests on the virtual clock run exactly the same code.

## When things go wrong

| What happens | What the arm does |
|---|---|
| Packet damaged, or NaN inside | Rejected and counted. The current plan goes on |
| Packets out of order or repeated | Anything older than the newest plan is dropped |
| One plan lost | The current plan has 0.8 s in it, so the next one arrives in time |
| The AI crashes | Finishes the plan it has, up to 1 s after its picture, then brakes and holds. Goes on by itself when plans return |
| Stop command | Brakes at once and stays stopped. New plans are ignored until an explicit resume |
| A plan with wild positions | Followed only inside the speed, acceleration, box and joint limits |

Finishing the plan when the AI goes silent is a choice. It rides through short network gaps, and it costs
up to a second of movement nobody is supervising. For work near people, `max_plan_age` should be much
shorter.

## The policy

A small network (about 290,000 weights) sees two 128 x 80 pictures taken 0.2 s apart, plus where the arm
is and will be. It returns 16 waypoints. It is never told where the part is or how fast the belt moves.

It learns by copying a hand-written teacher that does know. Copying good runs alone is not enough,
because small errors lead to places the teacher never went. So after the first round the policy drives,
and the teacher labels what it should have done there (DAgger). `models/policy.json` has the score after
every round.

## Known limits

- Everything is simulated. A real camera, real lighting and real friction would need retraining at least.
- The gripper always points down and does not turn. One kind of part, one colour.
- The arm's gravity compensation comes from the simulator, as it comes from the robot itself on a Panda.
- The timing numbers are from a virtual machine without a real-time kernel. They show what each technique
  is worth. They are not a guarantee.
- This is not certified safety. A real cell also needs a hardware emergency stop.
