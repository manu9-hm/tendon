// Measures what each real-time technique is worth. The same controller and simulation step run at
// 1 kHz while a network thread delivers plans, in four versions that each add one improvement:
//   simple     sleep_for(1 ms), and a mutex around the shared plan
//   deadline   + sleep until an absolute time
//   lockfree   + triple buffer instead of the mutex
//   realtime   + SCHED_FIFO priority and locked memory
// Prints one JSON line. Usage: loop_bench <version 0-3> <seconds> [scene]
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

#include "tendon/protocol.hpp"
#include "tendon/realtime.hpp"
#include "tendon/sim.hpp"
#include "tendon/triple_buffer.hpp"

using namespace tendon;

int main(int argc, char** argv) try {
  const int version = argc > 1 ? std::atoi(argv[1]) : 3;
  const double seconds = argc > 2 ? std::atof(argv[2]) : 5;
  Sim sim(argc > 3 ? argv[3] : "sim/cell.xml");
  Controller controller;
  controller.reset(sim.q());
  const Vec3 home = controller.commanded_pos();

  std::mutex lock;
  ActionChunk shared;
  bool fresh = false;
  TripleBuffer<ActionChunk> buffer;
  std::atomic<bool> running{true};
  std::atomic<Nanos> robot_time{0};

  std::thread network([&] {  // 500 packets a second, far above a real policy, to provoke clashes
    ActionChunk c;
    c.dt = 50 * kMs;
    c.count = 16;
    wire::Packet packet;
    while (running) {
      ++c.seq;
      c.obs_time = robot_time;
      for (int i = 0; i < c.count; ++i) {
        const float s = 0.05f * std::sin(c.obs_time * 1e-9f + 0.05f * i);
        c.actions[i] = {float(home.x()) + s, float(home.y()) + s, float(home.z()), 1};
      }
      const auto n = wire::encode(c, packet);
      if (version < 2) {
        std::lock_guard g(lock);
        if (wire::decode({packet.data(), n}, shared) == wire::Error::Ok) fresh = true;
      } else {
        ActionChunk d;
        if (wire::decode({packet.data(), n}, d) == wire::Error::Ok) buffer.write(d);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });

  const long steps = static_cast<long>(seconds * 1000);
  rt::Samples late(steps), work(steps), gap(steps);
  bool got_rt = false;
  Nanos total = 0;
  std::thread control([&] {
    if (version >= 3) got_rt = rt::lock_memory() && rt::make_realtime();
    const Nanos start = rt::now();
    Nanos deadline = start, last = start;
    ActionChunk plan;
    for (long i = 0; i < steps; ++i) {
      deadline += kMs;
      if (version == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      else rt::sleep_until(deadline);
      const Nanos woke = rt::now(), now = woke - start;
      late.add(std::max<Nanos>(0, woke - deadline));
      gap.add(woke - last);
      last = woke;
      if (version < 2) {
        std::lock_guard g(lock);
        if (fresh) controller.accept(shared, now), fresh = false;
      } else if (buffer.read(plan)) {
        controller.accept(plan, now);
      }
      sim.step(controller.update(now, sim.q(), sim.dq()));
      robot_time = now;
      work.add(rt::now() - woke);
    }
    total = rt::now() - start;
  });
  control.join();
  running = false;
  network.join();

  constexpr const char* names[] = {"simple", "deadline", "lockfree", "realtime"};
  std::printf("{\"version\": \"%s\", \"steps\": %ld, \"got_realtime\": %s, \"rate_hz\": %.1f, "
              "\"period_us\": {\"p50\": %.1f, \"p99\": %.1f, \"p99_9\": %.1f, \"max\": %.1f}, "
              "\"late_us\": {\"p50\": %.1f, \"p99\": %.1f, \"p99_9\": %.1f, \"max\": %.1f}, "
              "\"work_us\": {\"p50\": %.1f, \"p99\": %.1f, \"max\": %.1f}, \"missed\": %zu}\n",
              names[version], steps, got_rt ? "true" : "false", steps / (total * 1e-9),
              gap.percentile_us(50), gap.percentile_us(99), gap.percentile_us(99.9),
              gap.percentile_us(100), late.percentile_us(50), late.percentile_us(99),
              late.percentile_us(99.9), late.percentile_us(100), work.percentile_us(50),
              work.percentile_us(99), work.percentile_us(100), late.count_over(kMs));
} catch (const std::exception& e) {
  std::fprintf(stderr, "loop_bench: %s\n", e.what());
  return 1;
}
