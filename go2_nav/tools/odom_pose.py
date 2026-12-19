import math, rclpy, json
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
rclpy.init(); n = rclpy.create_node("odom_pose"); got = []
n.create_subscription(Odometry, "/odom", got.append, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
while not got: rclpy.spin_once(n, timeout_sec=0.2)
m = got[-1].pose.pose; q = m.orientation
yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
H = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "assets", "hub", "places.json")))["places"]["home"]
print(f"{m.position.x-H['x']:.3f} {m.position.y-H['y']:.3f} 0 0 0 {yaw:.3f}")
