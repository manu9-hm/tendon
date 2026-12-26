// The live robot side. Three threads:
//   control    1 kHz, real-time: newest plan in, controller, one simulation step
//   receive    UDP packets -> checked and decoded -> triple buffer
//   transmit   50 Hz: robot state (and the scene, for the AI side's camera) back to the AI
// Usage: robot_node [--scene sim/cell.xml] [--port 7001] [--bind 127.0.0.1] [--seconds 0]
//                   [--belt 0.10] [--no-rt]
#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string_view>
#include <thread>

#include "tendon/protocol.hpp"
#include "tendon/realtime.hpp"
#include "tendon/sim.hpp"
#include "tendon/triple_buffer.hpp"
#include "tendon/udp.hpp"

using namespace tendon;

namespace {
std::atomic<bool> running{true};
void on_signal(int) { running = false; }

struct Telemetry {
  wire::RobotState state;
  wire::SimMirror mirror;
};

// Anyone who sent a valid packet in the last two seconds gets the robot's state.
struct Client {
  sockaddr_in address{};
  Nanos expires = 0;
};
void remember(std::array<Client, 4>& clients, const sockaddr_in& from) {
  const auto same = [&](const Client& c) {
    return c.address.sin_addr.s_addr == from.sin_addr.s_addr && c.address.sin_port == from.sin_port;
  };
  auto slot = std::find_if(clients.begin(), clients.end(), same);
  if (slot == clients.end())  // take the place of whoever has been quiet the longest
    slot = std::min_element(clients.begin(), clients.end(),
                            [](const Client& a, const Client& b) { return a.expires < b.expires; });
  *slot = {from, rt::now() + 2000 * kMs};
}
}  // namespace

int main(int argc, char** argv) try {
  std::string scene = "sim/cell.xml", bind_ip = "127.0.0.1";
  int port = 7001;
  double seconds = 0, belt = 0.10;
  bool realtime = true;
  for (int i = 1; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--no-rt") {
      realtime = false;
      continue;
    }
    if (i + 1 == argc) throw std::runtime_error("missing value for " + std::string(a));
    const char* v = argv[++i];
    if (a == "--scene") scene = v;
    else if (a == "--bind") bind_ip = v;
    else if (a == "--port") port = std::atoi(v);
    else if (a == "--seconds") seconds = std::atof(v);
    else if (a == "--belt") belt = std::atof(v);
    else throw std::runtime_error("unknown option " + std::string(a));
  }
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  Sim sim(scene);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> part_x(0.49, 0.61);
  sim.reset(part_x(rng), -0.30, belt);
  Controller controller;
  controller.reset(sim.q());

  UdpSocket socket(bind_ip, static_cast<std::uint16_t>(port));
  TripleBuffer<ActionChunk> plans;
  TripleBuffer<Telemetry> telemetry;
  std::atomic<std::uint32_t> commands{0};  // one bit per command, so none can overwrite another
  std::atomic<std::uint64_t> received{0}, bad{0};
  std::mutex peer_lock;  // only the two network threads use this, never the control thread
  std::array<Client, 4> clients{};

  std::thread receive([&] {
    wire::Packet buffer;
    sockaddr_in from{};
    while (running) {
      const auto n = socket.receive(buffer, from);
      if (!n) continue;
      const std::span<const std::uint8_t> packet(buffer.data(), *n);
      wire::Type type{};
      wire::Error e = wire::check(packet, type);
      if (e == wire::Error::Ok && type == wire::Type::Chunk) {
        ActionChunk c;
        if ((e = wire::decode(packet, c)) == wire::Error::Ok) plans.write(c);
      } else if (e == wire::Error::Ok && type == wire::Type::Command) {
        wire::Command c{};
        if ((e = wire::decode(packet, c)) == wire::Error::Ok)
          commands.fetch_or(1u << static_cast<unsigned>(c));
      } else if (e == wire::Error::Ok) {
        e = wire::Error::BadType;
      }
      if (e != wire::Error::Ok) {
        ++bad;
        continue;
      }
      ++received;
      std::lock_guard lock(peer_lock);
      remember(clients, from);
    }
  });

  std::thread transmit([&] {
    wire::Packet packet;
    Telemetry t;
    std::uint32_t seq = 0;
    Nanos next = rt::now();
    while (running) {
      rt::sleep_until(next += 20 * kMs);
      if (!telemetry.read(t)) continue;
      std::array<Client, 4> targets;
      {
        std::lock_guard lock(peer_lock);
        targets = clients;
      }
      ++seq;
      for (const auto& c : targets) {
        if (rt::now() > c.expires) continue;
        socket.send({packet.data(), wire::encode(t.state, seq, packet)}, c.address);
        socket.send({packet.data(), wire::encode(t.mirror, seq, packet)}, c.address);
      }
    }
  });

  rt::Samples late(2'000'000), work(2'000'000);
  std::uint32_t parts_done = 0, parts_missed = 0;
  bool got_rt = false;

  std::thread control([&] {
    if (realtime) {
      rt::lock_memory();
      got_rt = rt::make_realtime();
    }
    const Nanos start = rt::now();
    Nanos deadline = start;
    ActionChunk plan;
    int in_bin_ms = 0;
    for (long tick = 0; running; ++tick) {
      deadline += kMs;
      rt::sleep_until(deadline);
      const Nanos woke = rt::now(), now = deadline - start;
      late.add(woke - deadline);

      const auto cmd = commands.exchange(0);
      if (cmd & (1u << static_cast<unsigned>(wire::Command::Resume))) controller.resume();
      if (cmd & (1u << static_cast<unsigned>(wire::Command::Stop))) controller.stop();  // stop wins
      if (plans.read(plan)) controller.accept(plan, now);
      sim.step(controller.update(now, sim.q(), sim.dq()));

      // Keep the line running: a new part when one lands in the bin or gets away.
      in_bin_ms = sim.part_in_bin() ? in_bin_ms + 1 : 0;
      const bool missed = sim.part().y() > 0.60 || sim.part().z() < 0.0;
      if (in_bin_ms > 800 || missed) {
        ++(missed ? parts_missed : parts_done);
        in_bin_ms = 0;
        sim.new_part(part_x(rng), -0.30);
      }

      if (tick % 10 == 0) {
        Telemetry t;
        t.state.time = t.mirror.time = now;
        const Vec7 q = sim.q(), dq = sim.dq();
        const Vec3 pos = controller.commanded_pos(), vel = controller.commanded_vel();
        for (int i = 0; i < 7; ++i) t.state.q[i] = q[i], t.state.dq[i] = dq[i];
        for (int i = 0; i < 3; ++i) t.state.cmd_pos[i] = pos[i], t.state.cmd_vel[i] = vel[i];
        t.state.grip = sim.grip();
        t.state.last_chunk = controller.last_chunk();
        t.state.mode = static_cast<std::uint32_t>(controller.mode());
        t.mirror.nq = sim.model()->nq;
        for (int i = 0; i < t.mirror.nq; ++i) t.mirror.qpos[i] = sim.data()->qpos[i];
        telemetry.write(t);
      }
      work.add(rt::now() - woke);
      if (seconds > 0 && now > seconds * 1e9) running = false;
    }
  });

  std::printf("robot_node on %s:%d, 1 kHz\n", bind_ip.c_str(), port);
  std::fflush(stdout);
  control.join();
  receive.join();
  transmit.join();
  std::printf("{\"steps\": %zu, \"realtime\": %s, \"late_us\": {\"p50\": %.1f, \"p99\": %.1f, "
              "\"p99_9\": %.1f, \"max\": %.1f}, \"work_us\": {\"p50\": %.1f, \"p99\": %.1f, "
              "\"max\": %.1f}, \"packets\": %lu, \"bad_packets\": %lu, \"parts_done\": %u, "
              "\"parts_missed\": %u}\n",
              late.size(), got_rt ? "true" : "false", late.percentile_us(50),
              late.percentile_us(99), late.percentile_us(99.9), late.percentile_us(100),
              work.percentile_us(50), work.percentile_us(99), work.percentile_us(100),
              received.load(), bad.load(), parts_done, parts_missed);
} catch (const std::exception& e) {
  std::fprintf(stderr, "robot_node: %s\n", e.what());
  return 1;
}
