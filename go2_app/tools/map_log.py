#!/usr/bin/env python3
"""Save every update of the flat map (/map) during a mapping run, at most one per second, for the reel:
    python3 go2_app/tools/map_log.py /tmp/g2r/C/maps      # SIGTERM to finish
Each file map_<n>.npz: grid (int8, -1 unknown, 0 free, 100 occupied), info (origin x, y, cell size), t (wall time)."""
import os, signal, sys, time
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rclpy.init()
node = rclpy.create_node("map_log")
state = {"n": 0, "last": 0.0}


def on_map(msg):
    if time.time() - state["last"] < 1.0:
        return
    state["last"] = time.time()
    i = msg.info
    np.savez_compressed(os.path.join(out, f"map_{state['n']:04d}.npz"),
                        grid=np.array(msg.data, dtype=np.int8).reshape(i.height, i.width),
                        info=np.array([i.origin.position.x, i.origin.position.y, i.resolution]), t=time.time())
    state["n"] += 1


qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
node.create_subscription(OccupancyGrid, "/map", on_map, qos)
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
while not stop:
    rclpy.spin_once(node, timeout_sec=0.1)
print("saved", state["n"], flush=True)
