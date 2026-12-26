// ROS 2 view of a running robot_node.
//   publishes  joint_states (sensor_msgs/JointState), tool_target (geometry_msgs/PointStamped)
//   services   stop, resume (std_srvs/Trigger)
// Plans do not go through ROS. They keep their own direct path to the 1 kHz loop.
#include <atomic>
#include <chrono>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <thread>

#include "tendon/protocol.hpp"
#include "tendon/udp.hpp"

using namespace std::chrono_literals;
using std_srvs::srv::Trigger;
namespace wire = tendon::wire;

class Bridge : public rclcpp::Node {
 public:
  Bridge()
      : Node("tendon_bridge"),
        socket_("0.0.0.0", 0),
        robot_(tendon::UdpSocket::address(
            declare_parameter<std::string>("robot_ip", "127.0.0.1"),
            static_cast<std::uint16_t>(declare_parameter<int>("robot_port", 7001)))) {
    joints_ = create_publisher<sensor_msgs::msg::JointState>("joint_states", rclcpp::SensorDataQoS());
    target_ = create_publisher<geometry_msgs::msg::PointStamped>("tool_target", 10);
    hello_ = create_wall_timer(500ms, [this] { send(wire::Command::Hello); });
    constexpr std::uint32_t kStopped = 2;
    stop_ = create_service<Trigger>("stop", [this](Trigger::Request::SharedPtr,
                                                   Trigger::Response::SharedPtr r) {
      confirm(wire::Command::Stop, [](auto mode) { return mode == kStopped; }, *r);
    });
    resume_ = create_service<Trigger>("resume", [this](Trigger::Request::SharedPtr,
                                                       Trigger::Response::SharedPtr r) {
      confirm(wire::Command::Resume, [](auto mode) { return mode != kStopped; }, *r);
    });
    receiver_ = std::thread([this] { receive(); });
  }
  ~Bridge() override {
    running_ = false;
    receiver_.join();
  }

 private:
  void send(wire::Command c) {
    wire::Packet p;
    socket_.send({p.data(), wire::encode(c, ++seq_, p)}, robot_);
  }

  // UDP can lose a packet, and a stop must not get lost. Repeat until the robot reports it happened.
  template <typename Done>
  void confirm(wire::Command c, Done done, Trigger::Response& r) {
    for (int i = 0; i < 50 && !r.success; ++i) {
      const auto before = states_.load();
      send(c);
      std::this_thread::sleep_for(20ms);
      r.success = states_ > before && done(mode_.load());
    }
    r.message = r.success ? "confirmed by the robot" : "no confirmation from the robot";
  }

  void receive() {
    wire::Packet buffer;
    sockaddr_in from{};
    while (running_) {
      const auto n = socket_.receive(buffer, from);
      wire::RobotState s;
      if (!n || wire::decode(std::span<const std::uint8_t>(buffer.data(), *n), s) != wire::Error::Ok)
        continue;
      mode_ = s.mode;
      ++states_;
      sensor_msgs::msg::JointState j;
      j.header.stamp = now();
      for (int i = 0; i < 7; ++i) {
        j.name.push_back("panda_joint" + std::to_string(i + 1));
        j.position.push_back(s.q[i]);
        j.velocity.push_back(s.dq[i]);
      }
      j.name.push_back("panda_finger_joint1");
      j.position.push_back(s.grip * 0.04);
      j.velocity.push_back(0);
      joints_->publish(j);
      geometry_msgs::msg::PointStamped t;
      t.header.stamp = j.header.stamp;
      t.header.frame_id = "panda_link0";
      t.point.x = s.cmd_pos[0], t.point.y = s.cmd_pos[1], t.point.z = s.cmd_pos[2];
      target_->publish(t);
    }
  }

  tendon::UdpSocket socket_;
  sockaddr_in robot_;
  std::atomic<std::uint32_t> seq_{0}, mode_{0};
  std::atomic<std::uint64_t> states_{0};
  std::atomic<bool> running_{true};
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joints_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr target_;
  rclcpp::Service<Trigger>::SharedPtr stop_, resume_;
  rclcpp::TimerBase::SharedPtr hello_;
  std::thread receiver_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Bridge>());
  rclcpp::shutdown();
}
