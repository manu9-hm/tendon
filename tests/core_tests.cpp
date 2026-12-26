#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <thread>

#include "tendon/controller.hpp"
#include "tendon/protocol.hpp"
#include "tendon/triple_buffer.hpp"

// Counts every heap allocation in this program, for the "no allocation in the loop" test. It replaces
// malloc itself, because Eigen calls malloc directly. Sanitizers bring their own malloc, so there the
// count stays at zero.
static std::atomic<long> allocations{0};
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
extern "C" void* __libc_malloc(std::size_t);
extern "C" void* malloc(std::size_t n) {
  ++allocations;
  return __libc_malloc(n);
}
#endif

using namespace tendon;

namespace {
ActionChunk line(Nanos obs, Vec3 from, Vec3 vel, int count = 16, float grip = 1) {
  ActionChunk c;
  c.obs_time = obs;
  c.dt = 50 * kMs;
  c.count = count;
  for (int i = 0; i < count; ++i) {
    const Vec3 p = from + vel * (0.05 * i);
    c.actions[i] = {float(p.x()), float(p.y()), float(p.z()), grip};
  }
  return c;
}

// A perfect arm: goes exactly where it is told. Enough to test the logic without a simulator.
struct PerfectArm {
  Controller controller;
  Nanos now = 0;
  explicit PerfectArm(PlaybackMode m = PlaybackMode::Blended) : controller(m) {
    controller.reset(panda::home());
  }
  void step() {
    const Vec7 q = controller.commanded_q();
    controller.update(now, q, Vec7::Zero());
    now += kMs;
  }
  Vec3 tip() const { return panda::forward(controller.commanded_q()).pos; }
};
}  // namespace

// ---------- protocol ----------

TEST(Protocol, KnownChecksum) {
  const std::uint8_t digits[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  EXPECT_EQ(wire::crc32(digits), 0xCBF43926u);  // the standard CRC-32 check value
}

TEST(Protocol, ChunkRoundTrip) {
  auto in = line(123456789, {0.5, -0.1, 0.3}, {0, 0.1, 0});
  in.seq = 42;
  wire::Packet p;
  const auto n = wire::encode(in, p);
  ActionChunk out;
  ASSERT_EQ(wire::decode({p.data(), n}, out), wire::Error::Ok);
  EXPECT_EQ(out.seq, 42u);
  EXPECT_EQ(out.obs_time, in.obs_time);
  EXPECT_EQ(out.count, in.count);
  for (int i = 0; i < in.count; ++i) EXPECT_EQ(out.actions[i].y, in.actions[i].y);
}

TEST(Protocol, EveryFlippedBitIsCaught) {
  wire::Packet p;
  const auto n = wire::encode(line(1000, {0.5, 0, 0.3}, {0, 0, 0}, 4), p);
  ActionChunk out;
  for (std::size_t bit = 0; bit < n * 8; ++bit) {
    p[bit / 8] ^= 1 << (bit % 8);
    EXPECT_NE(wire::decode({p.data(), n}, out), wire::Error::Ok) << "bit " << bit;
    p[bit / 8] ^= 1 << (bit % 8);
  }
}

TEST(Protocol, EveryShortenedPacketIsRejected) {
  wire::Packet p;
  const auto n = wire::encode(line(1000, {0.5, 0, 0.3}, {0, 0, 0}), p);
  ActionChunk out;
  for (std::size_t len = 0; len < n; ++len)
    EXPECT_NE(wire::decode({p.data(), len}, out), wire::Error::Ok);
}

TEST(Protocol, ValidChecksumWithBadValuesIsRejected) {
  wire::Packet p;
  ActionChunk out;
  auto c = line(1000, {0.5, 0, 0.3}, {0, 0, 0});
  c.actions[7].z = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(wire::decode({p.data(), wire::encode(c, p)}, out), wire::Error::NotFinite);
  c = line(1000, {0.5, 0, 0.3}, {0, 0, 0});
  c.dt = 0;  // would divide by zero
  EXPECT_EQ(wire::decode({p.data(), wire::encode(c, p)}, out), wire::Error::BadTiming);
  c = line(1000, {0.5, 0, 0.3}, {0, 0, 0}, 1);
  EXPECT_EQ(wire::decode({p.data(), wire::encode(c, p)}, out), wire::Error::BadCount);
}

TEST(Protocol, RandomBytesNeverCrash) {
  std::mt19937 rng(1);
  wire::Packet p;
  for (int i = 0; i < 200000; ++i) {
    const std::size_t n = rng() % (p.size() + 1);
    for (std::size_t k = 0; k < std::min<std::size_t>(n, 64); ++k) p[k] = rng();
    ActionChunk c;
    wire::RobotState s;
    wire::SimMirror m;
    wire::Command cmd;
    EXPECT_NE(wire::decode({p.data(), n}, c), wire::Error::Ok);
    wire::decode({p.data(), n}, s);
    wire::decode({p.data(), n}, m);
    wire::decode({p.data(), n}, cmd);
  }
}

// ---------- thread hand-off ----------

TEST(TripleBuffer, NeverTornAndNeverGoesBack) {
  struct Block {
    long v[64];
  };
  TripleBuffer<Block> buffer;
  constexpr long kWrites = 300000;
  std::thread writer([&] {
    Block b;
    for (long i = 1; i <= kWrites; ++i) {
      for (auto& x : b.v) x = i;
      buffer.write(b);
    }
  });
  Block b{};
  long last = 0;
  while (last < kWrites) {
    if (!buffer.read(b)) continue;
    for (auto x : b.v) ASSERT_EQ(x, b.v[0]);
    ASSERT_GT(b.v[0], last);
    last = b.v[0];
  }
  writer.join();
}

// ---------- plan playback ----------

TEST(ChunkPlayer, LatePlanIsJoinedAtTheRightMoment) {
  // The plan was made at t = 0 and arrives 200 ms later.
  const auto plan = line(0, {0.5, 0, 0.3}, {0, 0.1, 0});
  Reference r;
  ChunkPlayer aligned(PlaybackMode::Aligned), simple(PlaybackMode::FromStart);
  ASSERT_TRUE(aligned.accept(plan, 200 * kMs));
  ASSERT_TRUE(simple.accept(plan, 200 * kMs));
  ASSERT_TRUE(aligned.sample(200 * kMs, r));
  EXPECT_NEAR(r.pos.y(), 0.02, 1e-6);
  ASSERT_TRUE(simple.sample(200 * kMs, r));
  EXPECT_NEAR(r.pos.y(), 0.0, 1e-6);  // 2 cm behind the belt
}

TEST(ChunkPlayer, RejectsOldFutureAndExpiredPlans) {
  ChunkPlayer p;
  const Vec3 at(0.5, 0, 0.3), still = Vec3::Zero();
  EXPECT_TRUE(p.accept(line(100 * kMs, at, still), 200 * kMs));
  EXPECT_FALSE(p.accept(line(50 * kMs, at, still), 210 * kMs));    // overtaken on the network
  EXPECT_FALSE(p.accept(line(100 * kMs, at, still), 210 * kMs));   // duplicate
  EXPECT_FALSE(p.accept(line(500 * kMs, at, still), 210 * kMs));   // from the future
  EXPECT_FALSE(p.accept(line(150 * kMs, at, still), 5000 * kMs));  // everything in it is past
}

TEST(ChunkPlayer, EarlyPlanWaitsForItsStartTime) {
  ChunkPlayer p(PlaybackMode::Aligned);
  Reference r;
  p.accept(line(0, {0.50, 0, 0.3}, {0, 0, 0}), 0);
  auto next = line(100 * kMs, {0.60, 0, 0.3}, {0, 0, 0});
  next.lead = 200 * kMs;  // planned for t = 300 ms
  ASSERT_TRUE(p.accept(next, 150 * kMs));
  p.sample(299 * kMs, r);
  EXPECT_NEAR(r.pos.x(), 0.50, 1e-6);
  p.sample(300 * kMs, r);
  EXPECT_NEAR(r.pos.x(), 0.60, 1e-6);
}

TEST(ChunkPlayer, WaitingPlansTakeOverInOrderAndSurviveAFullQueue) {
  ChunkPlayer p(PlaybackMode::Aligned);
  Reference r;
  p.accept(line(0, {0.5, 0, 0.3}, {0, 0, 0}), 0);
  for (int i = 1; i <= 6; ++i) {  // two more than fit; the newest must win
    auto c = line(i * 10 * kMs, {0.5 + 0.01 * i, 0, 0.3}, {0, 0, 0});
    c.lead = 200 * kMs;
    c.seq = i;
    ASSERT_TRUE(p.accept(c, i * 10 * kMs));
  }
  EXPECT_EQ(p.seq(), 6u);
  for (int i = 3; i <= 6; ++i) {
    p.sample((200 + i * 10) * kMs, r);
    EXPECT_NEAR(r.pos.x(), 0.5 + 0.01 * i, 1e-6);
  }
}

TEST(ChunkPlayer, BlendHasNoStepInPositionOrSpeed) {
  ChunkPlayer p(PlaybackMode::Blended);
  p.accept(line(0, {0.50, 0.00, 0.3}, {0, 0.1, 0}), 0);
  Reference before, after;
  p.sample(300 * kMs, before);
  p.accept(line(200 * kMs, {0.53, 0.05, 0.3}, {0.1, -0.1, 0}), 300 * kMs);
  p.sample(300 * kMs, after);
  EXPECT_LT((after.pos - before.pos).norm(), 1e-9);
  EXPECT_LT((after.vel - before.vel).norm(), 1e-9);
  p.sample(421 * kMs, after);  // blend over: exactly on the new plan
  EXPECT_NEAR(after.pos.x(), 0.53 + 0.1 * 0.221, 1e-6);
}

// ---------- kinematics ----------

TEST(Kinematics, HomePointsStraightDown) {
  const auto pose = panda::forward(panda::home());
  EXPECT_NEAR(pose.rot(2, 2), -1, 1e-9);
  EXPECT_NEAR(pose.rot(0, 0), 1, 1e-6);
}

TEST(Kinematics, JacobianMatchesFiniteDifferences) {
  std::mt19937 rng(2);
  std::uniform_real_distribution<double> u(0, 1);
  for (int t = 0; t < 200; ++t) {
    Vec7 q;
    for (int i = 0; i < 7; ++i)
      q[i] = panda::q_min()[i] + u(rng) * (panda::q_max()[i] - panda::q_min()[i]);
    Jacobian J;
    const auto pose = panda::forward(q, J);
    for (int i = 0; i < 7; ++i) {
      constexpr double h = 1e-6;
      Vec7 moved = q;
      moved[i] += h;
      const auto next = panda::forward(moved);
      EXPECT_LT(((next.pos - pose.pos) / h - J.block<3, 1>(0, i)).norm(), 1e-4);
      const Mat3 w = (next.rot * pose.rot.transpose() - Mat3::Identity()) / h;
      EXPECT_LT((Vec3(w(2, 1), w(0, 2), w(1, 0)) - J.block<3, 1>(3, i)).norm(), 1e-4);
    }
  }
}

// ---------- controller and safety ----------

TEST(Controller, FollowsAMovingPlan) {
  PerfectArm arm;
  const Vec3 start = arm.tip(), vel(0, 0.1, 0);
  for (int i = 0; i < 2000; ++i) {
    if (i % 100 == 0) arm.controller.accept(line(arm.now, start + vel * (i * 1e-3), vel), arm.now);
    arm.step();
  }
  EXPECT_LT((arm.tip() - (start + vel * 2.0)).norm(), 1e-3);
  EXPECT_EQ(arm.controller.mode(), Mode::Track);
}

TEST(Controller, StopsWhenTheAiGoesSilentAndRecovers) {
  PerfectArm arm;
  const Vec3 start = arm.tip();
  arm.controller.accept(line(0, start, {0, 0.3, 0}), 0);
  for (int i = 0; i < 1000; ++i) arm.step();
  EXPECT_EQ(arm.controller.mode(), Mode::Hold);
  EXPECT_EQ(arm.controller.commanded_vel().norm(), 0);
  EXPECT_LT(arm.tip().y(), start.y() + 0.3 * 0.75 + 0.02);
  arm.controller.accept(line(arm.now, arm.tip(), {0, 0, 0}), arm.now);
  arm.step();
  EXPECT_EQ(arm.controller.mode(), Mode::Track);
}

TEST(Controller, StopCommandLatches) {
  PerfectArm arm;
  const Vec3 start = arm.tip();
  arm.controller.accept(line(0, start, {0, 0.4, 0}), 0);
  for (int i = 0; i < 300; ++i) arm.step();
  EXPECT_GT(arm.controller.commanded_vel().norm(), 0.3);
  arm.controller.stop();
  int ms = 0;
  while (arm.controller.commanded_vel().norm() > 0 && ms < 1000) arm.step(), ++ms;
  EXPECT_LE(ms, 60);  // 0.4 m/s at 8 m/s^2 is 50 ms
  arm.controller.accept(line(arm.now, start, {0, 0.4, 0}), arm.now);
  arm.step();
  EXPECT_EQ(arm.controller.mode(), Mode::Stopped);
  arm.controller.resume();
  EXPECT_EQ(arm.controller.mode(), Mode::Hold);
}

// Plans that are valid packets but terrible ideas: random points anywhere within two metres.
TEST(Controller, WildPlansNeverBreakTheLimits) {
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(-2, 2);
  const Limits lim;
  for (auto mode : {PlaybackMode::FromStart, PlaybackMode::Aligned, PlaybackMode::Blended}) {
    PerfectArm arm(mode);
    Vec7 last_q = arm.controller.commanded_q();
    for (int i = 0; i < 60000; ++i) {
      if (i % 70 == 0) {
        ActionChunk c;
        c.obs_time = arm.now;
        c.dt = 50 * kMs;
        c.count = 16;
        for (auto& a : c.actions) a = {u(rng), u(rng), u(rng), u(rng)};
        arm.controller.accept(c, arm.now);
      }
      arm.step();
      const Vec3 tip = arm.tip(), vel = arm.controller.commanded_vel();
      const Vec7 q = arm.controller.commanded_q();
      ASSERT_TRUE(q.allFinite());
      ASSERT_LE(vel.norm(), lim.max_speed + 1e-9);
      for (int k = 0; k < 3; ++k) {
        ASSERT_GE(tip[k], lim.box_min[k] - 0.005);
        ASSERT_LE(tip[k], lim.box_max[k] + 0.005);
      }
      for (int k = 0; k < 7; ++k) {
        ASSERT_GE(q[k], panda::q_min()[k]);
        ASSERT_LE(q[k], panda::q_max()[k]);
        ASSERT_LE(std::abs(q[k] - last_q[k]) / kStep, panda::dq_max()[k] + 1e-9);
      }
      last_q = q;
    }
  }
}

TEST(Controller, NeverAllocatesWhileRunning) {
  PerfectArm arm;
  const auto plan = line(0, arm.tip(), {0, 0.1, 0});
  arm.step();
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
  const long probe = allocations;
  const Eigen::MatrixXd heap = Eigen::MatrixXd::Zero(6 + int(arm.now & 1), 7);
  ASSERT_GT(allocations, probe) << heap.sum();  // the counter does see Eigen
#endif
  const long before = allocations;
  arm.controller.accept(plan, arm.now);
  for (int i = 0; i < 2000; ++i) arm.step();
  EXPECT_EQ(allocations - before, 0);
}
