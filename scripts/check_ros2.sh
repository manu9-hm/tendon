#!/usr/bin/env bash
# Builds the ROS 2 bridge and checks it against a live robot_node. Needs a sourced ROS 2 and a built
# robot_node in build/.
set -eo pipefail
cd "$(dirname "$0")/.."
colcon --log-base build/ros2_log build --base-paths ros2 --build-base build/ros2 --install-base build/ros2_install
source build/ros2_install/setup.bash
./build/robot_node --port 7055 --seconds 90 --no-rt >/dev/null & NODE=$!
ros2 run tendon_bridge bridge --ros-args -p robot_port:=7055 & BRIDGE=$!
trap 'kill $NODE $BRIDGE 2>/dev/null; pkill -f tendon_bridge/bridge || true' EXIT
sleep 3
timeout 20 ros2 topic echo --once --qos-reliability best_effort /joint_states | tee /tmp/joints
grep -q panda_joint7 /tmp/joints
timeout 20 ros2 service call /stop std_srvs/srv/Trigger | tee /tmp/stop
grep -q "success=True" /tmp/stop
timeout 20 ros2 service call /resume std_srvs/srv/Trigger | grep -q "success=True"
echo "ROS 2 bridge OK"
