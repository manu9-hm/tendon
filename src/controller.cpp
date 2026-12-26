#include "tendon/controller.hpp"

#include <algorithm>
#include <cmath>

namespace tendon {
namespace {
// Joint stiffness and damping, close to the values in Franka's own impedance example.
const Vec7 kStiffness = (Vec7() << 1000, 1000, 1000, 1000, 400, 300, 120).finished();
const Vec7 kDamping = (Vec7() << 65, 65, 65, 65, 35, 28, 15).finished();
const Vec7 kMaxTorque = (Vec7() << 87, 87, 87, 87, 12, 12, 12).finished();

Vec3 clamp_length(const Vec3& v, double max) {
  const double n = v.norm();
  return n > max ? Vec3(v * (max / n)) : v;
}
}  // namespace

Controller::Controller(PlaybackMode mode, Limits limits) : player_(mode), limits_(limits) {}

void Controller::reset(const Vec7& q) {
  q_cmd_ = q;
  dq_cmd_.setZero();
  const auto pose = panda::forward(q);
  pos_ = pose.pos;
  vel_.setZero();
  rot_ << 1, 0, 0, 0, -1, 0, 0, 0, -1;  // always point the gripper straight down
  grip_ = 1.0;
  mode_ = Mode::Hold;
  player_.clear();
}

void Controller::resume() {
  if (mode_ != Mode::Stopped) return;
  player_.clear();  // never continue a plan made before the stop
  mode_ = Mode::Hold;
}

Vec3 Controller::limited_velocity(Nanos now) {
  if (mode_ != Mode::Stopped) {
    Reference ref;
    if (player_.sample(now, ref) && now - player_.obs_time() <= limits_.max_plan_age) {
      mode_ = Mode::Track;
      grip_ = ref.grip > 0.5 ? 1.0 : 0.0;
      const Vec3 goal = ref.pos.cwiseMax(limits_.box_min).cwiseMin(limits_.box_max);
      const Vec3 error = goal - pos_;
      // Close the error quickly, but never faster than we could still brake from.
      const double dist = error.norm();
      const double speed = std::min(25.0 * dist, std::sqrt(limits_.max_accel * dist));
      Vec3 want = ref.vel;
      if (dist > 1e-9) want += error * (speed / dist);
      want = clamp_length(want, limits_.max_speed);
      return vel_ + clamp_length(want - vel_, limits_.max_accel * kStep);
    }
    mode_ = Mode::Hold;
  }
  return vel_ + clamp_length(-vel_, limits_.max_brake * kStep);
}

Command7 Controller::update(Nanos now, const Vec7& q, const Vec7& dq) {
  vel_ = limited_velocity(now);
  // Last line of defence for the box: whatever the plan or the limits did, do not step outside.
  for (int i = 0; i < 3; ++i) {
    const double next = pos_[i] + vel_[i] * kStep;
    if ((next < limits_.box_min[i] && vel_[i] < 0) || (next > limits_.box_max[i] && vel_[i] > 0))
      vel_[i] = 0;
  }

  Jacobian J;
  const auto pose = panda::forward(q_cmd_, J);
  Vec6 twist;
  twist.head<3>() = vel_ + 20.0 * (pos_ - pose.pos);  // also cancels numerical drift
  // Small-angle rotation error between the current and the wanted gripper orientation.
  const Mat3 err = rot_ * pose.rot.transpose();
  twist.tail<3>() = 10.0 * 0.5 *
                    Vec3(err(2, 1) - err(1, 2), err(0, 2) - err(2, 0), err(1, 0) - err(0, 1));
  dq_cmd_ = panda::solve_velocity(J, twist, q_cmd_, panda::home());

  // Too fast for a joint: slow all of them equally, so the path keeps its shape.
  const double over = (dq_cmd_.cwiseAbs().cwiseQuotient(panda::dq_max())).maxCoeff();
  if (over > 1.0) dq_cmd_ /= over;
  const Vec7 next = q_cmd_ + dq_cmd_ * kStep;
  for (int i = 0; i < 7; ++i) {
    const double lo = panda::q_min()[i] + limits_.joint_margin;
    const double hi = panda::q_max()[i] - limits_.joint_margin;
    if ((next[i] < lo && dq_cmd_[i] < 0) || (next[i] > hi && dq_cmd_[i] > 0)) dq_cmd_[i] = 0;
  }
  q_cmd_ += dq_cmd_ * kStep;
  pos_ += vel_ * kStep;
  if (over > 1.0) pos_ = panda::forward(q_cmd_).pos;  // the arm could not keep up: re-anchor

  Command7 out;
  out.torque = kStiffness.cwiseProduct(q_cmd_ - q) + kDamping.cwiseProduct(dq_cmd_ - dq);
  out.torque = out.torque.cwiseMax(-kMaxTorque).cwiseMin(kMaxTorque);
  out.grip = grip_;
  return out;
}

}  // namespace tendon
