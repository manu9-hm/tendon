#include "tendon/sim.hpp"

#include <cmath>
#include <stdexcept>

namespace tendon {
namespace {
int find(const mjModel* m, int type, const char* name) {
  const int id = mj_name2id(m, type, name);
  if (id < 0) throw std::runtime_error(std::string("scene has no ") + name);
  return id;
}
}  // namespace

Sim::Sim(const std::string& xml_path) {
  char error[512] = "";
  model_.reset(mj_loadXML(xml_path.c_str(), nullptr, error, sizeof error));
  if (!model_) throw std::runtime_error("cannot load scene: " + std::string(error));
  mjModel* m = model_.get();
  // The stock model drives each joint with a position servo. Turn those into plain torque motors, so
  // that our controller does the work.
  for (int i = 0; i < 7; ++i) {
    mju_zero(m->actuator_gainprm + i * mjNGAIN, mjNGAIN);
    mju_zero(m->actuator_biasprm + i * mjNBIAS, mjNBIAS);
    m->actuator_gainprm[i * mjNGAIN] = 1;
    m->actuator_biastype[i] = mjBIAS_NONE;
    m->actuator_ctrlrange[2 * i] = -87;
    m->actuator_ctrlrange[2 * i + 1] = 87;
  }
  data_.reset(mj_makeData(m));
  const int belt = find(m, mjOBJ_JOINT, "belt"), part = find(m, mjOBJ_JOINT, "part");
  belt_qpos_ = m->jnt_qposadr[belt];
  belt_dof_ = m->jnt_dofadr[belt];
  part_qpos_ = m->jnt_qposadr[part];
  part_dof_ = m->jnt_dofadr[part];
  finger_qpos_ = m->jnt_qposadr[find(m, mjOBJ_JOINT, "finger_joint1")];
  const int bin = find(m, mjOBJ_BODY, "bin");
  bin_ = Vec3(m->body_pos[3 * bin], m->body_pos[3 * bin + 1], m->body_pos[3 * bin + 2]);
  reset(0.55, -0.25, 0.1);
}

void Sim::reset(double part_x, double part_y, double belt_speed) {
  mj_resetData(model_.get(), data_.get());
  for (int i = 0; i < 7; ++i) data_->qpos[i] = panda::home()[i];
  data_->qpos[finger_qpos_] = data_->qpos[finger_qpos_ + 1] = 0.04;
  belt_speed_ = belt_speed;
  new_part(part_x, part_y);
}

void Sim::new_part(double x, double y) {
  mjtNum* p = data_->qpos + part_qpos_;
  p[0] = x, p[1] = y, p[2] = 0.121;
  p[3] = 1, p[4] = p[5] = p[6] = 0;
  mju_zero(data_->qvel + part_dof_, 6);
  data_->qvel[part_dof_ + 1] = belt_speed_;
  data_->qpos[belt_qpos_] = 0;
  mj_forward(model_.get(), data_.get());
}

void Sim::step(const Command7& cmd) {
  mjData* d = data_.get();
  for (int i = 0; i < 7; ++i) {
    d->ctrl[i] = cmd.torque[i];
    d->qfrc_applied[i] = d->qfrc_bias[i];  // the gravity compensation a real Panda does internally
  }
  d->ctrl[7] = 255 * cmd.grip;
  d->qvel[belt_dof_] = belt_speed_;
  mj_step(model_.get(), d);
}

Vec7 Sim::q() const { return Eigen::Map<const Vec7>(data_->qpos); }
Vec7 Sim::dq() const { return Eigen::Map<const Vec7>(data_->qvel); }
double Sim::grip() const {
  return (data_->qpos[finger_qpos_] + data_->qpos[finger_qpos_ + 1]) / 0.08;
}
Vec3 Sim::part() const { return Eigen::Map<const Vec3>(data_->qpos + part_qpos_); }
bool Sim::part_in_bin() const {
  const Vec3 d = part() - bin_;
  return std::abs(d.x()) < 0.09 && std::abs(d.y()) < 0.09 && d.z() < 0.10;
}

}  // namespace tendon
