#!/usr/bin/env python3
"""Coordinate frames for navigation, built from the twin's /odom.

    odom -> base_footprint   robot position on the floor and heading only (x, y, yaw)
    base_footprint -> base_link   height, roll and pitch of the body
    base_link -> hesai_lidar      where the lidar is bolted on (static)

base_footprint stays level while the body pitches and rolls with every step. Slicing the lidar cloud
into a flat scan in that frame keeps the floor out of the scan.
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

LIDAR_MOUNT = (0.1454, 0.0, 0.1331)  # same numbers as LIDAR_MOUNT in go2_twin/run.py


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


class TfFromOdom(Node):
    def __init__(self):
        super().__init__("tf_from_odom")
        self.broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        lidar = TransformStamped()
        lidar.header.stamp = self.get_clock().now().to_msg()
        lidar.header.frame_id = "base_link"
        lidar.child_frame_id = "hesai_lidar"
        lidar.transform.translation.x, lidar.transform.translation.y, lidar.transform.translation.z = LIDAR_MOUNT
        lidar.transform.rotation.w = 1.0
        self.static_broadcaster.sendTransform(lidar)
        # the twin publishes with DDS defaults (reliable); accept best-effort publishers too
        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos)

    def on_odom(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        half = 0.5 * yaw

        footprint = TransformStamped()
        footprint.header.stamp = msg.header.stamp
        footprint.header.frame_id = "odom"
        footprint.child_frame_id = "base_footprint"
        footprint.transform.translation.x = p.x
        footprint.transform.translation.y = p.y
        footprint.transform.rotation.z = math.sin(half)
        footprint.transform.rotation.w = math.cos(half)

        # what is left once the heading is taken out: height, roll and pitch
        rx, ry, rz, rw = quat_multiply((0.0, 0.0, -math.sin(half), math.cos(half)), (q.x, q.y, q.z, q.w))
        body = TransformStamped()
        body.header.stamp = msg.header.stamp
        body.header.frame_id = "base_footprint"
        body.child_frame_id = "base_link"
        body.transform.translation.z = p.z
        body.transform.rotation.x, body.transform.rotation.y = rx, ry
        body.transform.rotation.z, body.transform.rotation.w = rz, rw

        self.broadcaster.sendTransform([footprint, body])


def main():
    rclpy.init()
    node = TfFromOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
