#pragma once
#include "tendon/types.hpp"

// Kinematics of the Franka Panda, with the tool point between the fingertips.
namespace tendon::panda {

struct Pose {
  Vec3 pos;
  Mat3 rot;
};

const Vec7& q_min();
const Vec7& q_max();
const Vec7& dq_max();
const Vec7& home();  // gripper pointing straight down

Pose forward(const Vec7& q);
Pose forward(const Vec7& q, Jacobian& J);  // also the 6x7 Jacobian in the base frame

// Joint speeds that give the tool the speed `twist` (linear, angular), by damped least squares. The
// spare seventh joint is used to drift towards `rest`. Fixed-size maths: no heap allocation.
Vec7 solve_velocity(const Jacobian& J, const Vec6& twist, const Vec7& q, const Vec7& rest);

}  // namespace tendon::panda
