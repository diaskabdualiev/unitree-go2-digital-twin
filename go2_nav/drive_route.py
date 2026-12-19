#!/usr/bin/env python3
"""Walk the robot along a list of points with plain velocity commands, using the twin's exact /odom.

    python3 go2_nav/drive_route.py --speed 0.6 "4,14.2  10,14.2  10,17"

Points are x,y in the coordinates of the scene [m]. No map and no obstacle avoidance: the route itself
must be free. Used to drive the robot around while a map is being recorded (slam3d.launch.py).
Prints the pose at every point; exit code 1 if a point is not reached in time.
"""

import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("route", help='Points "x,y x,y ...".')
parser.add_argument("--speed", type=float, default=0.6, help="Walking speed [m/s].")
parser.add_argument("--reach", type=float, default=0.2, help="A point counts as reached within this distance [m].")
parser.add_argument("--timeout", type=float, default=60.0, help="Give up on a point after this long [s].")
args = parser.parse_args()
route = [tuple(float(v) for v in p.split(",")) for p in args.route.split()]

rclpy.init()
node = rclpy.create_node("drive_route")
pose = {}


def on_odom(msg):
    q = msg.pose.pose.orientation
    pose.update(x=msg.pose.pose.position.x, y=msg.pose.pose.position.y,
                yaw=math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


node.create_subscription(Odometry, "/odom", on_odom, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
node.create_subscription(Odometry, "/odom", on_odom, 5)  # whichever reliability the publisher offers
pub = node.create_publisher(Twist, "/cmd_vel", 5)


def spin(seconds):
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.02)


spin(1.0)
if not pose:
    sys.exit("no /odom: is the twin running in this DDS domain?")
print(f"start {pose['x']:.2f} {pose['y']:.2f} yaw {math.degrees(pose['yaw']):.0f}", flush=True)
ok = True
for i, (tx, ty) in enumerate(route):
    t0 = time.time()
    while True:
        spin(0.05)
        dx, dy = tx - pose["x"], ty - pose["y"]
        dist = math.hypot(dx, dy)
        if dist < args.reach:
            break
        if time.time() - t0 > args.timeout:
            ok = False
            break
        err = math.atan2(math.sin(math.atan2(dy, dx) - pose["yaw"]), math.cos(math.atan2(dy, dx) - pose["yaw"]))
        cmd = Twist()
        cmd.angular.z = max(-0.9, min(0.9, 1.8 * err))
        if abs(err) < 0.5:  # facing the point: walk, correcting sideways drift
            cmd.linear.x = min(args.speed, 0.3 + dist)
            cmd.linear.y = max(-0.2, min(0.2, 1.0 * dist * math.sin(err)))
        pub.publish(cmd)
    print(f"{i + 1}/{len(route)} target {tx:.2f} {ty:.2f}  at {pose['x']:.2f} {pose['y']:.2f}  {time.time() - t0:.0f} s"
          + ("" if dist < args.reach else "  NOT REACHED"), flush=True)
    if not ok:
        break
for _ in range(10):
    pub.publish(Twist())
    spin(0.05)
sys.exit(0 if ok else 1)
