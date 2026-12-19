#!/usr/bin/env python3
"""Stand-in for the robot's IMU, built from the twin's /odom: body orientation and turn rate on /imu.

RTAB-Map uses it to know which way is down (keeps the 3D map level) and as a first guess of rotation
between two lidar scans. Position from /odom is not passed on. No linear acceleration is published.
"""

import rclpy
import rclpy.executors
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu


class ImuFromOdom(Node):
    def __init__(self):
        super().__init__("imu_from_odom")
        self.pub = self.create_publisher(Imu, "/imu", 50)
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos)

    def on_odom(self, msg: Odometry):
        imu = Imu()
        imu.header.stamp = msg.header.stamp
        imu.header.frame_id = "base_link"
        imu.orientation = msg.pose.pose.orientation
        imu.angular_velocity = msg.twist.twist.angular  # /odom carries body-frame rates
        imu.orientation_covariance[0] = imu.orientation_covariance[4] = imu.orientation_covariance[8] = 1e-4
        imu.angular_velocity_covariance[0] = imu.angular_velocity_covariance[4] = 1e-4
        imu.angular_velocity_covariance[8] = 1e-4
        imu.linear_acceleration_covariance[0] = -1.0  # not provided
        self.pub.publish(imu)


def main():
    rclpy.init()
    try:
        rclpy.spin(ImuFromOdom())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
