#include "tendon/kinematics.hpp"

#include <cmath>

namespace tendon::panda {
namespace {
struct Link {
  double a, d, cos_alpha, sin_alpha;
};
// Franka's published Denavit-Hartenberg parameters (Craig convention).
constexpr std::array<Link, 7> kLinks{{{0, 0.333, 1, 0},
                                      {0, 0, 0, -1},
                                      {0, 0.316, 0, 1},
                                      {0.0825, 0, 0, 1},
                                      {-0.0825, 0.384, 0, -1},
                                      {0, 0, 0, 1},
                                      {0.088, 0, 0, 1}}};
constexpr double kFlangeToTip = 0.107 + 0.1034;
}  // namespace

const Vec7& q_min() {
  static const Vec7 v =
      (Vec7() << -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973).finished();
  return v;
}
const Vec7& q_max() {
  static const Vec7 v =
      (Vec7() << 2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973).finished();
  return v;
}
const Vec7& dq_max() {
  static const Vec7 v = (Vec7() << 2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61).finished();
  return v;
}
const Vec7& home() {
  static const Vec7 v = (Vec7() << 0, -0.3, 0, -2.3, 0, 2.0, 0.785398).finished();
  return v;
}

Pose forward(const Vec7& q, Jacobian& J) {
  Mat3 R = Mat3::Identity();
  Vec3 p = Vec3::Zero();
  std::array<Vec3, 7> axis, origin;
  for (int i = 0; i < 7; ++i) {
    const Link& l = kLinks[i];
    const double c = std::cos(q[i]), s = std::sin(q[i]);
    p += R * Vec3(l.a, -l.sin_alpha * l.d, l.cos_alpha * l.d);
    Mat3 step;
    step << c, -s, 0,                                   //
        s * l.cos_alpha, c * l.cos_alpha, -l.sin_alpha,  //
        s * l.sin_alpha, c * l.sin_alpha, l.cos_alpha;
    R = R * step;
    axis[i] = R.col(2);
    origin[i] = p;
  }
  const Vec3 tip = p + R.col(2) * kFlangeToTip;
  for (int i = 0; i < 7; ++i) {
    J.block<3, 1>(0, i) = axis[i].cross(tip - origin[i]);
    J.block<3, 1>(3, i) = axis[i];
  }
  constexpr double h = 0.70710678118654752;  // the hand is mounted turned by -45 degrees
  Mat3 hand;
  hand << h, h, 0, -h, h, 0, 0, 0, 1;
  return {tip, R * hand};
}

Pose forward(const Vec7& q) {
  Jacobian unused;
  return forward(q, unused);
}

Vec7 solve_velocity(const Jacobian& J, const Vec6& twist, const Vec7& q, const Vec7& rest) {
  constexpr double damping = 1e-3;
  Eigen::Matrix<double, 6, 6> A = J * J.transpose();
  A.diagonal().array() += damping * damping;
  const Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(A);
  const Vec7 drift = 0.5 * (rest - q);
  const Vec6 rhs = twist - J * drift;
  return drift + J.transpose() * ldlt.solve(rhs);
}

}  // namespace tendon::panda
