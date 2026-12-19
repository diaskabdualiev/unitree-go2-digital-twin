#!/usr/bin/env python3
"""Delivery run for the Go2 twin in the hub scene: home -> shop pickup bay -> room -> home.

    source go2_nav/env.sh
    python3 go2_nav/delivery.py room_102                 # one order
    python3 go2_nav/delivery.py room_102 room_201 ...    # several orders in a row
    python3 go2_nav/delivery.py --go lounge              # just walk to a place
    python3 go2_nav/delivery.py --list

Needs the twin (--scene hub), go2_ctrl on a walking policy and nav.launch.py with maps/hub_3d.db.
Places come from assets/hub/places.json (written by scenes/hub.py) in scene coordinates; the map began at
the home pad, so map = scene - home. Each leg is one Nav2 NavigateToPose goal. After each leg the script
prints the time and how far the robot really is from the place (true pose from the twin's /odom).
"""

import argparse
import json
import math
import os
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("rooms", nargs="*", help="Where to deliver, e.g. room_102.")
parser.add_argument("--go", help="Walk to this place and stop (no order).")
parser.add_argument("--list", action="store_true", help="Print the places and exit.")
parser.add_argument("--places", default=os.path.join(PROJECT, "assets", "hub", "places.json"))
parser.add_argument("--wait", type=float, default=5.0, help="Pause for loading and for handing over [s].")
parser.add_argument("--timeout", type=float, default=180.0, help="Give up on a leg after this long [s].")
parser.add_argument("--parcel_flag", default="/tmp/go2_parcel",
                    help="File that shows the parcel on the robot's back in the twin (run.py --parcel_flag): "
                    "written after loading, removed after handing over. Empty = off.")
parser.add_argument("--status", default="", help="Keep this JSON file up to date with the stage of the order and the "
                    "robot's true pose (read by go2_app/server.py for the order page).")
parser.add_argument("--report", default="", help="Append one JSON line per order to this file.")
args = parser.parse_args()

with open(args.places) as f:
    PLACES = json.load(f)["places"]
if args.list:
    for name, p in PLACES.items():
        print(f"{name:12s} {p['title']:28s} x {p['x']:6.2f}  y {p['y']:6.2f}  yaw {p['yaw_deg']:4.0f}")
    sys.exit(0)
for name in args.rooms + ([args.go] if args.go else []):
    if name not in PLACES:
        sys.exit(f"unknown place {name!r}; see --list")
HOME = PLACES["home"]

rclpy.init()
node = rclpy.create_node("delivery")
truth = {}


def on_odom(msg):
    q = msg.pose.pose.orientation
    truth.update(x=msg.pose.pose.position.x, y=msg.pose.pose.position.y,
                 yaw=math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
    tick()


status = {"room": "", "stage": "idle", "parcel": False, "t0": 0.0, "written": 0.0}


def tick(force=False, **change):
    """Write the status file (at most 5 times a second, or at once when something changed)."""
    status.update(change)
    if not args.status or not (force or change or time.time() - status["written"] > 0.2):
        return
    status["written"] = time.time()
    data = {k: status[k] for k in ("room", "stage", "parcel", "t0")}
    data.update(t=round(time.time(), 2), x=round(truth.get("x", HOME["x"]), 3), y=round(truth.get("y", HOME["y"]), 3),
                yaw=round(truth.get("yaw", 0.0), 3))
    with open(args.status + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(args.status + ".tmp", args.status)


node.create_subscription(Odometry, "/odom", on_odom, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
nav = ActionClient(node, NavigateToPose, "navigate_to_pose")
if not nav.wait_for_server(timeout_sec=20.0):
    sys.exit("Nav2 is not running (no navigate_to_pose action)")


def go(name):
    """Walk to a place. Returns (reached, seconds, true distance to the place [m])."""
    p = PLACES[name]
    goal = NavigateToPose.Goal()
    goal.pose = PoseStamped()
    goal.pose.header.frame_id = "map"
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x = p["x"] - HOME["x"]
    goal.pose.pose.position.y = p["y"] - HOME["y"]
    yaw = math.radians(p["yaw_deg"] - HOME["yaw_deg"])
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    t0 = time.time()
    sent = nav.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, sent, timeout_sec=10.0)
    handle = sent.result()
    if handle is None or not handle.accepted:
        print(f"  {name}: goal rejected", flush=True)
        return False, 0.0, float("nan")
    result = handle.get_result_async()
    while not result.done() and time.time() - t0 < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not result.done():
        handle.cancel_goal_async()
        status = "timeout"
    else:
        status = "ok" if result.result().status == GoalStatus.STATUS_SUCCEEDED else f"failed ({result.result().status})"
    seconds = time.time() - t0
    miss = math.hypot(truth["x"] - p["x"], truth["y"] - p["y"]) if truth else float("nan")
    print(f"  -> {name:12s} {status:12s} {seconds:5.1f} s   {miss:.2f} m from the place", flush=True)
    return status == "ok", seconds, miss


def parcel(on):
    """Show or hide the parcel on the robot's back in the twin."""
    tick(parcel=on)
    if not args.parcel_flag:
        return
    if on:
        open(args.parcel_flag, "w").close()
    elif os.path.exists(args.parcel_flag):
        os.remove(args.parcel_flag)


def pause(what):
    print(f"  {what}, {args.wait:.0f} s", flush=True)
    end = time.time() + args.wait
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)


if args.go:
    sys.exit(0 if go(args.go)[0] else 1)

done = 0
for n, room in enumerate(args.rooms, 1):
    print(f"order {n}/{len(args.rooms)}: shop -> {room} ({PLACES[room]['title']})", flush=True)
    t0, legs, ok = time.time(), [], True
    tick(room=room, t0=t0, stage="to_shop")
    for place, after in (("shop_pickup", "loading the order"), (room, "handing the order over"), ("home", None)):
        tick(stage={"shop_pickup": "to_shop", "home": "to_home"}.get(place, "to_room"))
        reached, seconds, miss = go(place)
        legs.append({"to": place, "ok": reached, "s": round(seconds, 1), "miss_m": round(miss, 2)})
        if not reached:
            ok = False
            break
        if after:
            tick(stage="loading" if place == "shop_pickup" else "handover")
            pause(after)
            parcel(place == "shop_pickup")  # loaded at the pickup bay, handed over in the room
    done += ok
    tick(stage="done" if ok else "failed")
    print(f"  order {'DELIVERED' if ok else 'FAILED'} in {time.time() - t0:.0f} s", flush=True)
    if args.report:
        with open(args.report, "a") as f:
            f.write(json.dumps({"room": room, "ok": ok, "s": round(time.time() - t0, 1), "legs": legs}) + "\n")
    if not ok:
        parcel(False)
        go("home")
print(f"delivered {done} of {len(args.rooms)}", flush=True)
sys.exit(0 if done == len(args.rooms) else 1)
