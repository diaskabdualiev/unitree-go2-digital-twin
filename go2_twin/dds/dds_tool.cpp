// Small DDS helper for checking the twin without ROS.
//   dds_tool echo <seconds> [domain]              count messages on rt/lidar_points and rt/odom
//   dds_tool cmdvel <vx> <vy> <wz> <seconds> [domain]   publish geometry_msgs/Twist on rt/cmd_vel at 20 Hz
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#include <unitree/idl/ros2/Odometry_.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/idl/ros2/Twist_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "echo" && argc >= 3) {
        const double seconds = std::atof(argv[2]);
        unitree::robot::ChannelFactory::Instance()->Init(argc > 3 ? std::atoi(argv[3]) : 0, "lo");
        std::atomic<int> clouds{0}, odoms{0};
        std::atomic<uint32_t> points{0};
        std::string frame;
        double x = 0, y = 0, z = 0;
        unitree::robot::ChannelSubscriber<sensor_msgs::msg::dds_::PointCloud2_> cloud_sub("rt/lidar_points");
        cloud_sub.InitChannel([&](const void* m) {
            const auto* msg = static_cast<const sensor_msgs::msg::dds_::PointCloud2_*>(m);
            ++clouds;
            points = msg->width();
            frame = msg->header().frame_id();
        });
        unitree::robot::ChannelSubscriber<nav_msgs::msg::dds_::Odometry_> odom_sub("rt/odom");
        odom_sub.InitChannel([&](const void* m) {
            const auto* msg = static_cast<const nav_msgs::msg::dds_::Odometry_*>(m);
            ++odoms;
            x = msg->pose().pose().position().x();
            y = msg->pose().pose().position().y();
            z = msg->pose().pose().position().z();
        });
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        std::cout << "lidar_points: " << clouds.load() / seconds << " Hz, " << points.load() << " points, frame '" << frame << "'\n"
                  << "odom: " << odoms.load() / seconds << " Hz, last position (" << x << ", " << y << ", " << z << ")\n";
        return 0;
    }
    if (mode == "cmdvel" && argc >= 6) {
        unitree::robot::ChannelFactory::Instance()->Init(argc > 6 ? std::atoi(argv[6]) : 0, "lo");
        unitree::robot::ChannelPublisher<geometry_msgs::msg::dds_::Twist_> pub("rt/cmd_vel");
        pub.InitChannel();
        geometry_msgs::msg::dds_::Twist_ msg;
        msg.linear().x(std::atof(argv[2]));
        msg.linear().y(std::atof(argv[3]));
        msg.angular().z(std::atof(argv[4]));
        const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(std::atof(argv[5]));
        while (std::chrono::steady_clock::now() < end) {
            pub.Write(msg);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return 0;
    }
    std::cerr << "usage: dds_tool echo <seconds> [domain] | dds_tool cmdvel <vx> <vy> <wz> <seconds> [domain]\n";
    return 2;
}
