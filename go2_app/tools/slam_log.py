#!/usr/bin/env python3
"""Log what the navigation stack sees during a run, for the reel: robot pose on the map, the planned path,
the lidar scan, and (once, on exit) the map and the global costmap.

    python3 go2_app/tools/slam_log.py /tmp/go2_reel/slam        # Ctrl+C or SIGTERM to finish

Writes slam.jsonl (one line per event, wall time t) and grids.npz (map, costmap with their origin and cell size).
"""

import json
import math
import os
import signal
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rclpy.init()
node = rclpy.create_node("slam_log")
log = open(os.path.join(out, "slam.jsonl"), "w")
tf = Buffer()
TransformListener(tf, node)
grids, last = {}, {"scan": 0.0, "pose": 0.0}


def write(kind, **data):
    log.write(json.dumps(dict(t=round(time.time(), 3), kind=kind, **data)) + "\n")


def on_plan(msg):
    pts = [[round(p.pose.position.x, 2), round(p.pose.position.y, 2)] for p in msg.poses[::4]]
    if msg.poses:
        pts.append([round(msg.poses[-1].pose.position.x, 2), round(msg.poses[-1].pose.position.y, 2)])
    write("plan", pts=pts)


def on_scan(msg):
    if time.time() - last["scan"] < 0.2:
        return
    last["scan"] = time.time()
    r = np.array(msg.ranges[::3], dtype=float)
    a = msg.angle_min + msg.angle_increment * 3 * np.arange(len(r))
    ok = np.isfinite(r) & (r < 25.0)
    write("scan", r=[round(float(v), 2) for v in r[ok]], a=[round(float(v), 3) for v in a[ok]])


def on_grid(name):
    def cb(msg):
        i = msg.info
        grids[name] = (np.array(msg.data, dtype=np.int8).reshape(i.height, i.width),
                       np.array([i.origin.position.x, i.origin.position.y, i.resolution]))
    return cb


latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
node.create_subscription(Path, "/plan", on_plan, 5)
node.create_subscription(LaserScan, "/scan", on_scan, QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
node.create_subscription(OccupancyGrid, "/map", on_grid("map"), latched)
node.create_subscription(OccupancyGrid, "/global_costmap/costmap", on_grid("cost"), latched)
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
try:
    while not stop:
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.time() - last["pose"] >= 0.1 and tf.can_transform("map", "base_link", rclpy.time.Time()):
            last["pose"] = time.time()
            t = tf.lookup_transform("map", "base_link", rclpy.time.Time()).transform
            q = t.rotation
            write("pose", x=round(t.translation.x, 3), y=round(t.translation.y, 3),
                  yaw=round(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), 3))
except KeyboardInterrupt:
    pass
log.close()
np.savez_compressed(os.path.join(out, "grids.npz"), **{k: v[0] for k, v in grids.items()},
                    **{k + "_info": v[1] for k, v in grids.items()})
print("saved", list(grids), flush=True)
