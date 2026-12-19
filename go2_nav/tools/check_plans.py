import json, math, sys, rclpy
from rclpy.action import ActionClient
from nav2_msgs.action import ComputePathToPose
from geometry_msgs.msg import PoseStamped
rclpy.init(); n = rclpy.create_node("check_plans")
c = ActionClient(n, ComputePathToPose, "compute_path_to_pose")
if not c.wait_for_server(timeout_sec=20): print("no planner"); sys.exit(1)
P = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "assets", "hub", "places.json")))["places"]; H = P["home"]
ok = 0
for k, p in P.items():
    g = ComputePathToPose.Goal(); ps = PoseStamped(); ps.header.frame_id = "map"
    ps.pose.position.x = p["x"] - H["x"]; ps.pose.position.y = p["y"] - H["y"]
    y = math.radians(p["yaw_deg"]); ps.pose.orientation.z = math.sin(y/2); ps.pose.orientation.w = math.cos(y/2)
    g.goal = ps; g.use_start = False
    f = c.send_goal_async(g); rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    gh = f.result()
    if not gh or not gh.accepted: print(k, "rejected"); continue
    r = gh.get_result_async(); rclpy.spin_until_future_complete(n, r, timeout_sec=20)
    res = r.result(); path = res.result.path.poses if res else []
    L = sum(math.dist((a.pose.position.x, a.pose.position.y), (b.pose.position.x, b.pose.position.y)) for a, b in zip(path, path[1:]))
    print(f"{k:12s} {'OK' if path else 'NO PATH'}  poses={len(path)} length={L:.1f} m err={getattr(res.result,'error_code',None) if res else None}")
    ok += bool(path)
print(f"paths {ok}/{len(P)}")
