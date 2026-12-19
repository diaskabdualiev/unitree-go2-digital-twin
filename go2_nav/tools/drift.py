import json, math, sys, time, rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener
rclpy.init(); n = rclpy.create_node("drift"); od = []
n.create_subscription(Odometry, "/odom", od.append, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
b = Buffer(); TransformListener(b, n)
H = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "assets", "hub", "places.json")))["places"]["home"]
t0 = time.time()
while time.time() - t0 < 10:
    rclpy.spin_once(n, timeout_sec=0.1)
    if od and b.can_transform("map", "base_link", rclpy.time.Time()):
        t = b.lookup_transform("map", "base_link", rclpy.time.Time()).transform.translation
        o = od[-1].pose.pose.position
        d = math.hypot(t.x + H["x"] - o.x, t.y + H["y"] - o.y)
        print(f"drift {d:.2f} m  map+home=({t.x+H['x']:.2f},{t.y+H['y']:.2f}) odom=({o.x:.2f},{o.y:.2f})"); sys.exit(0 if d <= 0.3 else 2)
print("no tf"); sys.exit(3)
