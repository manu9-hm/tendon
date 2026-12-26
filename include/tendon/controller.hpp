#pragma once
#include "tendon/chunk_player.hpp"
#include "tendon/kinematics.hpp"

namespace tendon {

enum class Mode : std::uint32_t {
  Hold = 0,     // no usable plan: slow down and stay put. Ends by itself when a new plan arrives
  Track = 1,    // following the AI
  Stopped = 2,  // stop command: stays stopped until resume()
};

struct Limits {
  double max_speed = 0.9;      // m/s at the tool
  double max_accel = 6.0;      // m/s^2
  double max_brake = 8.0;      // m/s^2 when stopping
  Vec3 box_min{0.15, -0.55, 0.115};  // the tool may never leave this box
  Vec3 box_max{0.75, 0.55, 0.70};
  Nanos max_plan_age = 1000 * kMs;    // stop following a plan whose camera frame is older than this
  double joint_margin = 0.05;        // rad kept clear of the joint limits
};

struct Command7 {
  Vec7 torque = Vec7::Zero();
  double grip = 1.0;
};

// Runs once per millisecond. Everything between the AI's plan and the motor torques is here:
//   plan -> reference -> speed/acceleration/box limits -> joint speeds -> joint limits -> torque
// It takes the time as an argument and never touches a clock, a lock, the heap or the network, so the
// same code runs on the live 1 kHz thread and in the faster-than-real-time tests.
class Controller {
 public:
  explicit Controller(PlaybackMode mode = PlaybackMode::Blended, Limits limits = {});

  void reset(const Vec7& q);
  bool accept(const ActionChunk& chunk, Nanos now) { return player_.accept(chunk, now); }
  void stop() { mode_ = Mode::Stopped; }
  void resume();

  Command7 update(Nanos now, const Vec7& q, const Vec7& dq);

  Mode mode() const { return mode_; }
  std::uint32_t last_chunk() const { return player_.seq(); }
  const Vec3& commanded_pos() const { return pos_; }
  const Vec3& commanded_vel() const { return vel_; }
  const Vec7& commanded_q() const { return q_cmd_; }

 private:
  Vec3 limited_velocity(Nanos now);

  ChunkPlayer player_;
  Limits limits_;
  Mode mode_ = Mode::Hold;
  Vec3 pos_ = Vec3::Zero(), vel_ = Vec3::Zero();
  Mat3 rot_ = Mat3::Identity();
  Vec7 q_cmd_ = Vec7::Zero(), dq_cmd_ = Vec7::Zero();
  double grip_ = 1.0;
};

constexpr double kStep = 1e-3;  // seconds per control step

}  // namespace tendon
