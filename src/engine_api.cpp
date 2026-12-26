// A small C interface so that Python can run the real controller and the simulated cell on a virtual
// clock. An episode of ten seconds takes well under a second and gives the same result every time.
#include <algorithm>
#include <cstring>

#include "tendon/link_emulator.hpp"
#include "tendon/protocol.hpp"
#include "tendon/sim.hpp"

using namespace tendon;

namespace {
struct Engine {
  Engine(const char* xml, int mode) : sim(xml), controller(static_cast<PlaybackMode>(mode)) {
    controller.reset(sim.q());
  }
  Sim sim;
  Controller controller;
  LinkEmulator link;
  Nanos now = 0;
  Vec3 last_vel = Vec3::Zero(), last_acc = Vec3::Zero();
  double peak_acc = 0, jerk_sq = 0;
  long samples = 0, held_ms = 0, rejected = 0;
};
thread_local std::string last_error;
}  // namespace

extern "C" {
struct TendonStatus {
  double time;
  double q[7], dq[7];
  double tcp[3], tcp_vel[3];          // measured
  double cmd_pos[3], cmd_vel[3];      // commanded
  double grip;
  double part[3];
  double belt_speed;
  double peak_accel, rms_jerk;
  int mode, last_chunk, in_bin, held_ms, rejected;
};

const char* tendon_error() { return last_error.c_str(); }

void* tendon_create(const char* xml, int mode) try {
  return new Engine(xml, mode);
} catch (const std::exception& e) {
  last_error = e.what();
  return nullptr;
}
void tendon_destroy(void* h) { delete static_cast<Engine*>(h); }

void tendon_reset(void* h, double x, double y, double belt_speed) {
  auto& e = *static_cast<Engine*>(h);
  e.sim.reset(x, y, belt_speed);
  e.controller.reset(e.sim.q());
  e.now = 0;
  e.last_vel.setZero();
  e.last_acc.setZero();
  e.peak_acc = e.jerk_sq = 0;
  e.samples = e.held_ms = e.rejected = 0;
  e.link.configure({}, 0);
}

void tendon_link(void* h, double delay_ms, double jitter_ms, double loss, unsigned seed) {
  static_cast<Engine*>(h)->link.configure({delay_ms, jitter_ms, loss}, seed);
}
void tendon_send(void* h, const std::uint8_t* bytes, int n) {
  auto& e = *static_cast<Engine*>(h);
  e.link.send({bytes, static_cast<std::size_t>(n)}, e.now);
}
void tendon_stop(void* h) { static_cast<Engine*>(h)->controller.stop(); }
void tendon_resume(void* h) { static_cast<Engine*>(h)->controller.resume(); }

void tendon_step(void* h, int ms) {
  auto& e = *static_cast<Engine*>(h);
  for (int i = 0; i < ms; ++i) {
    e.link.poll(e.now, [&](std::span<const std::uint8_t> p) {
      ActionChunk c;
      if (wire::decode(p, c) != wire::Error::Ok || !e.controller.accept(c, e.now)) ++e.rejected;
    });
    e.sim.step(e.controller.update(e.now, e.sim.q(), e.sim.dq()));
    e.now += kMs;
    if (e.controller.mode() != Mode::Track) ++e.held_ms;
    // Smoothness of the motion the arm really made, from its joints, over 10 ms windows.
    if (e.now % (10 * kMs) == 0) {
      Jacobian J;
      panda::forward(e.sim.q(), J);
      const Vec3 vel = J.topRows<3>() * e.sim.dq();
      const Vec3 acc = (vel - e.last_vel) / 0.01;
      e.peak_acc = std::max(e.peak_acc, acc.norm());
      e.jerk_sq += ((acc - e.last_acc) / 0.01).squaredNorm();
      e.last_vel = vel;
      e.last_acc = acc;
      ++e.samples;
    }
  }
}

void tendon_status(void* h, TendonStatus* s) {
  auto& e = *static_cast<Engine*>(h);
  const Vec7 q = e.sim.q(), dq = e.sim.dq();
  Jacobian J;
  const auto pose = panda::forward(q, J);
  const Vec3 vel = J.topRows<3>() * dq, part = e.sim.part();
  s->time = e.now * 1e-9;
  std::copy_n(q.data(), 7, s->q);
  std::copy_n(dq.data(), 7, s->dq);
  std::copy_n(pose.pos.data(), 3, s->tcp);
  std::copy_n(vel.data(), 3, s->tcp_vel);
  std::copy_n(e.controller.commanded_pos().data(), 3, s->cmd_pos);
  std::copy_n(e.controller.commanded_vel().data(), 3, s->cmd_vel);
  s->grip = e.sim.grip();
  std::copy_n(part.data(), 3, s->part);
  s->belt_speed = e.sim.belt_speed();
  s->peak_accel = e.peak_acc;
  s->rms_jerk = e.samples ? std::sqrt(e.jerk_sq / e.samples) : 0;
  s->mode = static_cast<int>(e.controller.mode());
  s->last_chunk = static_cast<int>(e.controller.last_chunk());
  s->in_bin = e.sim.part_in_bin();
  s->held_ms = static_cast<int>(e.held_ms);
  s->rejected = static_cast<int>(e.rejected);
}

int tendon_qpos(void* h, double* out, int n) {
  auto& e = *static_cast<Engine*>(h);
  const int nq = e.sim.model()->nq;
  if (n >= nq) std::copy_n(e.sim.data()->qpos, nq, out);
  return nq;
}
}
