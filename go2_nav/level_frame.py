#!/usr/bin/env python3
"""Publishes the frame base_level from /imu: same origin as base_link, same heading, but not tilted.

The body pitches and rolls with every step. Cutting the lidar cloud into a flat scan in base_level
keeps the cut horizontal, so the floor does not show up in the scan as an obstacle.
"""

import math

import rclpy
import rclpy.executors
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster


class LevelFrame(Node):
    def __init__(self):
        super().__init__("level_frame")
        self.broadcaster = TransformBroadcaster(self)
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Imu, "/imu", self.on_imu, qos)

    def on_imu(self, msg: Imu):
        q = msg.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        # base_link -> base_level = inverse(body orientation) * (yaw only)
        cz, sz = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        ix, iy, iz, iw = -q.x, -q.y, -q.z, q.w
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = "base_link"
        t.child_frame_id = "base_level"
        t.transform.rotation.x = ix * cz + iy * sz
        t.transform.rotation.y = iy * cz - ix * sz
        t.transform.rotation.z = iw * sz + iz * cz
        t.transform.rotation.w = iw * cz - iz * sz
        self.broadcaster.sendTransform(t)


def main():
    rclpy.init()
    try:
        rclpy.spin(LevelFrame())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
