// DDS side of the Go2 digital twin.
//
// Makes a simulator look like a Go2 to anything built on unitree_sdk2 (e.g. go2_ctrl):
// it listens to motor commands on "rt/lowcmd" and publishes "rt/lowstate" and
// "rt/sportmodestate". The logic mirrors Go2Bridge in unitree_mujoco; the simulator
// (Python, Isaac Lab) calls the C functions below through ctypes once per physics step.
//
// All arrays of 12 are in Unitree SDK motor order:
//   FR_hip FR_thigh FR_calf  FL_hip FL_thigh FL_calf  RR_hip RR_thigh RR_calf  RL_hip RL_thigh RL_calf

#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>

#include <unitree/dds_wrapper/robots/go2/go2.h>
#include <unitree/idl/ros2/Odometry_.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/idl/ros2/String_.hpp>
#include <atomic>
#include <unitree/dds_wrapper/common/Subscription.h>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

namespace
{
constexpr int kNumMotors = 12;

using LowCmdSub = unitree::robot::go2::subscription::LowCmd;
using LowStatePub = unitree::robot::go2::publisher::LowState;
using HighStatePub = unitree::robot::go2::publisher::SportModeState;

std::shared_ptr<LowCmdSub> g_lowcmd;
std::unique_ptr<LowStatePub> g_lowstate;
std::unique_ptr<HighStatePub> g_highstate;

// ROS 2 compatible topics. ROS 2 (with rmw_cyclonedds_cpp) sees the DDS topic "rt/<name>" as "/<name>",
// and these message types are the ROS 2 ones, so no ROS installation is needed on this side.
using CloudMsg = sensor_msgs::msg::dds_::PointCloud2_;
using OdomMsg = nav_msgs::msg::dds_::Odometry_;
std::unique_ptr<unitree::robot::ChannelPublisher<CloudMsg>> g_cloud;
std::unique_ptr<unitree::robot::ChannelPublisher<OdomMsg>> g_odom;

// "put the robot back on its feet" requests from the controller (key R), topic rt/twin_reset
std::unique_ptr<unitree::robot::ChannelSubscriber<std_msgs::msg::dds_::String_>> g_reset;
std::atomic<int> g_reset_requests{0};

void set_stamp(std_msgs::msg::dds_::Header_& header, double stamp_s, const char* frame_id)
{
    const double whole = std::floor(stamp_s);
    header.stamp().sec(static_cast<int32_t>(whole));
    header.stamp().nanosec(static_cast<uint32_t>((stamp_s - whole) * 1e9));
    header.frame_id(frame_id);
}
} // namespace

extern "C" {

// Returns 0 on success. `iface` is the network interface, "lo" for same-machine use.
int go2dds_init(int domain_id, const char* iface)
{
    try {
        unitree::robot::ChannelFactory::Instance()->Init(domain_id, iface);
        g_lowcmd = std::make_shared<LowCmdSub>("rt/lowcmd");
        g_lowstate = std::make_unique<LowStatePub>();
        g_highstate = std::make_unique<HighStatePub>();
        g_cloud = std::make_unique<unitree::robot::ChannelPublisher<CloudMsg>>("rt/lidar_points");
        g_cloud->InitChannel();
        g_odom = std::make_unique<unitree::robot::ChannelPublisher<OdomMsg>>("rt/odom");
        g_odom->InitChannel();
        g_reset = std::make_unique<unitree::robot::ChannelSubscriber<std_msgs::msg::dds_::String_>>("rt/twin_reset");
        g_reset->InitChannel([](const void*) { g_reset_requests++; }, 1);
    } catch (...) {
        return 1;
    }
    return 0;
}

// Copies the newest motor command into the five arrays (12 floats each).
// Returns 1 while a controller is sending commands, 0 if none arrived recently
// (the arrays are then filled with zeros, i.e. limp motors).
int go2dds_get_cmd(float* q, float* dq, float* kp, float* kd, float* tau)
{
    if (!g_lowcmd || g_lowcmd->isTimeout()) {
        for (int i = 0; i < kNumMotors; ++i) { q[i] = dq[i] = kp[i] = kd[i] = tau[i] = 0.f; }
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_lowcmd->mutex_);
    for (int i = 0; i < kNumMotors; ++i) {
        const auto& m = g_lowcmd->msg_.motor_cmd()[i];
        q[i] = m.q();
        dq[i] = m.dq();
        kp[i] = m.kp();
        kd[i] = m.kd();
        tau[i] = m.tau();
    }
    return 1;
}

// Publishes the robot state.
//   q, dq, tau : 12 floats, joint position [rad], velocity [rad/s], torque [N*m]
//   quat_wxyz  : base orientation, world frame, (w, x, y, z)
//   gyro       : base angular velocity in the base frame [rad/s]
//   acc        : accelerometer reading in the base frame [m/s^2] (reads +g on z at rest)
//   pos, vel   : base position [m] and linear velocity [m/s] in the world frame
//   tick       : simulation time [ms]
void go2dds_set_state(const float* q, const float* dq, const float* tau, const float* quat_wxyz, const float* gyro,
                      const float* acc, const float* pos, const float* vel, uint32_t tick)
{
    if (g_lowstate && g_lowstate->trylock()) {
        auto& msg = g_lowstate->msg_;
        for (int i = 0; i < kNumMotors; ++i) {
            msg.motor_state()[i].q() = q[i];
            msg.motor_state()[i].dq() = dq[i];
            msg.motor_state()[i].tau_est() = tau[i];
        }
        const double w = quat_wxyz[0], x = quat_wxyz[1], y = quat_wxyz[2], z = quat_wxyz[3];
        for (int i = 0; i < 4; ++i) { msg.imu_state().quaternion()[i] = quat_wxyz[i]; }
        msg.imu_state().rpy()[0] = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
        msg.imu_state().rpy()[1] = std::asin(std::fmax(-1.0, std::fmin(1.0, 2 * (w * y - z * x))));
        msg.imu_state().rpy()[2] = std::atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
        for (int i = 0; i < 3; ++i) {
            msg.imu_state().gyroscope()[i] = gyro[i];
            msg.imu_state().accelerometer()[i] = acc[i];
        }
        msg.tick() = tick;
        g_lowstate->unlockAndPublish();
    }
    if (g_highstate && g_highstate->trylock()) {
        for (int i = 0; i < 3; ++i) {
            g_highstate->msg_.position()[i] = pos[i];
            g_highstate->msg_.velocity()[i] = vel[i];
        }
        g_highstate->unlockAndPublish();
    }
}

// Publishes one lidar revolution as sensor_msgs/PointCloud2 on "rt/lidar_points" (ROS 2: /lidar_points).
//   xyzi    : count * 4 floats, (x, y, z, intensity) per point, in the sensor frame [m]
//   stamp_s : time of the scan [s], same clock as the odometry
void go2dds_publish_cloud(const char* frame_id, double stamp_s, const float* xyzi, uint32_t count)
{
    if (!g_cloud) return;
    static CloudMsg msg;
    if (msg.fields().empty()) {
        const char* names[4] = {"x", "y", "z", "intensity"};
        for (uint32_t i = 0; i < 4; ++i) {
            sensor_msgs::msg::dds_::PointField_ field;
            field.name(names[i]);
            field.offset(4 * i);
            field.datatype(7); // FLOAT32
            field.count(1);
            msg.fields().push_back(field);
        }
        msg.height(1);
        msg.point_step(16);
        msg.is_bigendian(false);
        msg.is_dense(true);
    }
    set_stamp(msg.header(), stamp_s, frame_id);
    msg.width(count);
    msg.row_step(16 * count);
    const auto* bytes = reinterpret_cast<const uint8_t*>(xyzi);
    msg.data().assign(bytes, bytes + 16 * static_cast<size_t>(count));
    g_cloud->Write(msg);
}

// Publishes nav_msgs/Odometry on "rt/odom" (ROS 2: /odom): pose of base_link in the odom frame,
// velocities in the base frame.
//   pos (3) [m], quat_xyzw (4), lin_vel_b (3) [m/s], ang_vel_b (3) [rad/s]
void go2dds_publish_odom(double stamp_s, const double* pos, const double* quat_xyzw, const double* lin_vel_b,
                         const double* ang_vel_b)
{
    if (!g_odom) return;
    static OdomMsg msg;
    set_stamp(msg.header(), stamp_s, "odom");
    msg.child_frame_id("base_link");
    auto& pose = msg.pose().pose();
    pose.position().x(pos[0]);
    pose.position().y(pos[1]);
    pose.position().z(pos[2]);
    pose.orientation().x(quat_xyzw[0]);
    pose.orientation().y(quat_xyzw[1]);
    pose.orientation().z(quat_xyzw[2]);
    pose.orientation().w(quat_xyzw[3]);
    auto& twist = msg.twist().twist();
    twist.linear().x(lin_vel_b[0]);
    twist.linear().y(lin_vel_b[1]);
    twist.linear().z(lin_vel_b[2]);
    twist.angular().x(ang_vel_b[0]);
    twist.angular().y(ang_vel_b[1]);
    twist.angular().z(ang_vel_b[2]);
    g_odom->Write(msg);
}

// Returns 1 once for every reset request received since the last call.
int go2dds_take_reset()
{
    return g_reset_requests.exchange(0) > 0 ? 1 : 0;
}

void go2dds_shutdown()
{
    g_lowcmd.reset();
    g_lowstate.reset();
    g_highstate.reset();
    g_cloud.reset();
    g_odom.reset();
}

} // extern "C"
