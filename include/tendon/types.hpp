#pragma once
#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <cstdint>

namespace tendon {

using Nanos = std::int64_t;
constexpr Nanos kMs = 1'000'000;

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat3 = Eigen::Matrix3d;
using Jacobian = Eigen::Matrix<double, 6, 7>;

// One waypoint from the AI: where the gripper should be, and how open (0 = closed, 1 = open).
struct Action {
  float x{}, y{}, z{}, grip{};
};

constexpr std::size_t kMaxActions = 32;

// A short plan from the AI. Waypoint k is meant for obs_time + lead + k * dt.
//
// obs_time is the ROBOT's clock at the moment the camera frame was taken. The AI only echoes it back,
// so the two machines never have to agree on the time. `lead` is how far ahead the AI planned to
// make up for its own delay: the robot keeps following the old plan until this one starts.
struct ActionChunk {
  std::uint32_t seq{};
  Nanos obs_time{};
  std::uint32_t lead{};
  std::uint32_t dt{};
  std::uint16_t count{};
  std::array<Action, kMaxActions> actions{};

  Nanos start_time() const { return obs_time + lead; }
  Nanos end_time() const { return start_time() + static_cast<Nanos>(dt) * (count - 1); }
};

}  // namespace tendon
