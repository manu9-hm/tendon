#pragma once
#include <mujoco/mujoco.h>

#include <memory>
#include <string>

#include "tendon/controller.hpp"

namespace tendon {

// The simulated cell: Panda arm, moving conveyor, one part, one bin. Stands in for the real robot and
// takes the same thing a real Panda takes, joint torques on top of its built-in gravity compensation.
class Sim {
 public:
  explicit Sim(const std::string& xml_path);

  void reset(double part_x, double part_y, double belt_speed);
  void new_part(double part_x, double part_y);  // puts the part back on the belt, arm untouched
  void step(const Command7& cmd);

  Vec7 q() const;
  Vec7 dq() const;
  double grip() const;  // measured opening, 0 to 1
  Vec3 part() const;
  bool part_in_bin() const;
  double belt_speed() const { return belt_speed_; }
  const mjModel* model() const { return model_.get(); }
  const mjData* data() const { return data_.get(); }

 private:
  struct ModelDeleter { void operator()(mjModel* m) const { mj_deleteModel(m); } };
  struct DataDeleter { void operator()(mjData* d) const { mj_deleteData(d); } };
  std::unique_ptr<mjModel, ModelDeleter> model_;
  std::unique_ptr<mjData, DataDeleter> data_;
  int belt_qpos_, belt_dof_, part_qpos_, part_dof_, finger_qpos_;
  Vec3 bin_;
  double belt_speed_ = 0;
};

}  // namespace tendon
