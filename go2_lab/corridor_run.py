"""Run a trained Go2 policy through the championship corridor (pallets -> krails -> tiles), autonomously.

A waypoint follower turns the route of assets/arena/corridor.json into velocity commands; the policy does
the walking. The robot pose comes from the simulator (no localisation). N robots run at once, each in its
own physics world on the same corridor (they do not touch each other); every robot gets one attempt.

Run from the IsaacLab folder:

    GO2_CORRIDOR_POLICY=arena GO2_RUNS=10 LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run --no-sync \\
        python ../go2_lab/corridor_run.py --task Unitree-Go2-Corridor --checkpoint <model.pt>

GO2_CORRIDOR_POLICY=blind runs the blind rough-terrain policy (task of the same name, 45 inputs) instead.
GO2_TRACE=<file.npz> saves the motion of robot 0 (base pose, joints, height-map points) for the replay.
Prints one line per robot and a summary: how far each got (which course it finished) and the time.

Video: add --video --video_length <steps> (50 steps per second). The Kit (RTX) camera follows robot 0 from
GO2_CAM_EYE (offset from the robot, world frame, default -1.6,-2.2,1.3) looking at GO2_CAM_LOOK (also an
offset); GO2_CAM_WORLD=1 makes it a fixed camera in scene coordinates; GO2_CAM_SIZE=1080x1920 for a vertical
frame. GO2_SCAN_VIS=1 draws the height-map points of robot 0 coloured by height. GO2_LIDAR_VIS=1 draws two
lidars: the 16-beam one on its back (pink; it cannot see the floor nearer than about 1.7 m) and the Go2's own
L1 under the head, which looks down (points of the last second, coloured by height). GO2_POV=<file.mp4> also
writes what a head camera gives: the colour picture with the obstacles of objects_corridor.json marked (the
boxes come from the scene description, not from a trained detector; a QR code is really read by OpenCV when
it is near enough) and the depth picture below it. Clips of the Kit camera land in videos/play next to the
checkpoint.

GO2_START=x,y,yaw_deg starts somewhere else (GO2_START_Z = floor height there), GO2_WP0 = index of the first
waypoint to go to: to try a policy on one course alone.
"""

import json
import math
import os
import subprocess

import _env  # noqa: F401  (sets sys.path and model paths)

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

import unitree_rl_lab.tasks  # noqa: F401, E402  (registers the Unitree-Go2-* tasks)
from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402
from isaaclab_rl.entrypoints.backends import play_rsl_rl  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2.velocity_env_cfg import RobotArenaEnvCfg, RobotRoughEnvCfg  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORRIDOR_USD = os.environ.get("GO2_USD") or os.path.join(PROJECT, "assets", "arena", "corridor.usdc")
PLACES = json.load(open(os.path.join(PROJECT, "assets", "arena", "corridor.json")))["places"]
POLICY = os.environ.get("GO2_CORRIDOR_POLICY", "arena")
RUNS = int(os.environ.get("GO2_RUNS", "10"))
TRACE = os.environ.get("GO2_TRACE", "")
TIME_LIMIT_S = float(os.environ.get("GO2_TIME_LIMIT", "90"))
# waypoint follower
V_MAX = float(os.environ.get("GO2_V_MAX", "0.6"))  # forward speed on a straight [m/s]
REACH = float(os.environ.get("GO2_REACH", "0.20"))  # a waypoint counts as reached within this distance [m]
YAW_GAIN, YAW_MAX = 1.8, 1.0
SIDE_GAIN, SIDE_MAX = 0.8, 0.3
# The policy hardly turns on the spot when it stands across a step (2026-12-06): keep some forward speed
# while turning, up to this heading error [rad].
VX_MIN = float(os.environ.get("GO2_VX_MIN", "0.0"))
VX_MIN_ERR = 1.75
# Follower: "wp" (default) or "pp" = pure pursuit (as Nav2's Regulated Pure Pursuit): steer at a point LOOKAHEAD metres ahead on
# the route polyline, so the robot turns on arcs while walking. "wp" = turn towards the next waypoint.
# With "wp" the robot stops and turns on the spot at sharp corners, which the policy does badly next to
# steps and rails (2026-12-06: 85 % stuck at the K-rails entry).
FOLLOWER = os.environ.get("GO2_FOLLOWER", "wp")
LINGER_S = float(os.environ.get("GO2_LINGER", "0"))  # keep running this long after every robot finished or fell
NO_RESET = os.environ.get("GO2_NO_RESET") == "1"
LOOKAHEAD = float(os.environ.get("GO2_LOOKAHEAD", "0.6"))
WP0 = int(os.environ.get("GO2_WP0", "0"))
POV_FILE = os.environ.get("GO2_POV", "")
POV_SIZE = (1080, 656)  # two of these, one above the other, fill the middle of a 1080 x 1920 frame

BASE = RobotArenaEnvCfg if POLICY == "arena" else RobotRoughEnvCfg


@configclass
class CorridorCfg(BASE):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = RUNS
        self.scene.env_spacing = 0.0  # every robot on the same corridor
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=CORRIDOR_USD,
            env_spacing=0.0,
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
        )
        if POLICY == "arena":
            # same grid as in training, cast against the corridor (several meshes, so the multi-mesh caster)
            self.scene.height_scanner = MultiMeshRayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/base",
                offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
                ray_alignment="yaw",
                pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
                mesh_prim_paths=[
                    MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/ground", merge_prim_meshes=True, track_mesh_transforms=False)
                ],
                update_period=self.decimation * self.sim.dt,
                debug_vis=False,
            )
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.events.push_robot = None
        self.events.add_base_mass = None
        if os.environ.get("GO2_FRICTION"):
            # one friction for all feet instead of the training range 0.3-1.2 (rubber on plywood is about 0.8)
            f = float(os.environ["GO2_FRICTION"])
            self.events.physics_material.params["static_friction_range"] = (f, f)
            self.events.physics_material.params["dynamic_friction_range"] = (f, f)
        x, y, yaw = (float(v) for v in os.environ["GO2_START"].split(",")) if os.environ.get("GO2_START") else PLACES["start"]
        z = float(os.environ.get("GO2_START_Z", "0"))
        self.events.reset_base.params["pose_range"] = {"x": (x, x), "y": (y, y), "z": (z, z), "yaw": (math.radians(yaw),) * 2}
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = 0.0
        cmd.resampling_time_range = (1e6, 1e6)
        cmd.debug_vis = False
        # The follower below writes the command itself. With the heading mode of the Arena task left on, the
        # command term replaced the turn rate of 80 % of the robots by its own heading control, clipped to the
        # zero range set here: those robots never saw a turn command and stood at the first sharp corner.
        # Every corridor result before this fix (2026-12-06, "2 of 10") was measured with that bug.
        if hasattr(cmd, "heading_command"):
            cmd.heading_command = False
            cmd.rel_heading_envs = 0.0
        for ranges in (cmd.ranges, cmd.limit_ranges):
            ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
        self.episode_length_s = TIME_LIMIT_S + LINGER_S + 5.0
        if NO_RESET:
            # for video: a fallen robot stays where it fell instead of being put back at the start
            self.terminations.base_contact = None
            self.terminations.bad_orientation = None
        if os.environ.get("GO2_LIDAR_VIS") == "1":
            # Hesai XT16 on the back, as in the twin (go2_twin/run.py); only to show the point cloud
            self.scene.lidar = MultiMeshRayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/base",
                offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.1454, 0.0, 0.1331)),
                ray_alignment="base",
                pattern_cfg=patterns.LidarPatternCfg(
                    channels=16, vertical_fov_range=(-15.0, 15.0), horizontal_fov_range=(-180.0, 180.0), horizontal_res=0.36
                ),
                max_distance=30.0,
                update_period=0.1,
                mesh_prim_paths=[
                    MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/ground", merge_prim_meshes=True, track_mesh_transforms=False)
                ],
                debug_vis=False,  # drawn by _run with smaller markers
            )
            # The Go2's own lidar (Unitree L1) under the head: 360 x 90 deg, about 21600 points a second at
            # 11 Hz, its axis points down and 15 deg forward (radar_joint of the Go2 URDF). This one sees the
            # floor at the feet. Rays are cast on the course only: the robot's own legs do not shade them.
            self.scene.lidar_down = MultiMeshRayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/base",
                offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.28945, 0.0, -0.046825), rot=(0.0, 0.99134, 0.0, 0.13133)),
                ray_alignment="base",
                pattern_cfg=patterns.LidarPatternCfg(
                    channels=18, vertical_fov_range=(2.5, 87.5), horizontal_fov_range=(-180.0, 180.0), horizontal_res=3.0
                ),
                max_distance=20.0,
                update_period=1.0 / 11.0,
                mesh_prim_paths=[
                    MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/ground", merge_prim_meshes=True, track_mesh_transforms=False)
                ],
                debug_vis=False,
            )
        if POV_FILE:
            # what a head camera gives (approach D): colour and depth; written by PovRecorder
            from isaaclab.sensors import CameraCfg

            self.scene.front_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
                offset=CameraCfg.OffsetCfg(pos=(0.30, 0.0, 0.06), rot=(0.0, 0.1305262, 0.0, 0.9914449), convention="world"),
                update_period=0.02,
                update_latest_camera_pose=True,  # the marks are projected with this pose
                width=POV_SIZE[0],
                height=POV_SIZE[1],
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.05, 50.0)),
            )
        if os.environ.get("GO2_CAM_EYE") is not None or os.environ.get("GO2_VIDEO") == "1":
            from isaaclab_visualizers.kit import KitVisualizerCfg

            eye = tuple(float(v) for v in os.environ.get("GO2_CAM_EYE", "-1.6,-2.2,1.3").split(","))
            look = tuple(float(v) for v in os.environ.get("GO2_CAM_LOOK", "0,0.4,0").split(","))
            width, height = (int(v) for v in os.environ.get("GO2_CAM_SIZE", "1920x1080").split("x"))
            focal = float(os.environ.get("GO2_CAM_FOCAL", "16"))
            if os.environ.get("GO2_CAM_WORLD") == "1":  # fixed camera: eye and look are scene coordinates
                vis = KitVisualizerCfg(headless=True, window_width=width, window_height=height, origin_type="world",
                                       eye=eye, lookat=look, focal_length=focal)
            else:  # follows robot 0: eye and look are offsets from it (world axes)
                vis = KitVisualizerCfg(headless=True, window_width=width, window_height=height, origin_type="asset",
                                       origin_track_path="robot", eye=eye, lookat=look, focal_length=focal)
            self.sim.visualizer_cfgs = [vis]

    def play_mode(self):
        pass  # keep this layout


gym.register(
    id="Unitree-Go2-Corridor",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:CorridorCfg",
        "play_env_cfg_entry_point": f"{__name__}:CorridorCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:Go2PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

_captured = {}
_create_runner = play_rsl_rl.create_rsl_rl_runner


def _capture_env(env, agent_cfg, *args, **kwargs):
    _captured["env"] = env.unwrapped
    return _create_runner(env, agent_cfg, *args, **kwargs)


def _t(x):
    return x.torch if hasattr(x, "torch") else torch.as_tensor(x)


def _yaw(q):  # (w, x, y, z) or (x, y, z, w): Isaac Lab 3.0 data is xyzw
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


SCAN_COLOURS = [(0.10, 0.25, 1.0), (0.0, 0.75, 1.0), (0.0, 1.0, 0.55), (0.6, 1.0, 0.0), (1.0, 0.8, 0.0), (1.0, 0.35, 0.0)]
SCAN_BIN = 0.04  # m of height per colour: blue = concrete ... orange = 20 cm and up


def _markers(env):
    """Own markers for robot 0 (the built-in debug markers are big, one colour and drawn for every robot)."""
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    def glow(colour, radius):
        return sim_utils.SphereCfg(radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour, emissive_color=colour))

    scan = lidar = down = None
    trail = []  # the last scans of the L1, to show what an elevation map is built from
    if os.environ.get("GO2_SCAN_VIS") == "1" and "height_scanner" in env.scene.keys():
        cfg = VisualizationMarkersCfg(prim_path="/Visuals/go2_scan", markers={f"h{i}": glow(c, 0.014) for i, c in enumerate(SCAN_COLOURS)})
        scan = VisualizationMarkers(cfg)
    if os.environ.get("GO2_LIDAR_VIS") == "1" and "lidar" in env.scene.keys():
        lidar = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/go2_lidar", markers={"p": glow((1.0, 0.1, 0.6), 0.006)}))
        down = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/go2_lidar_down", markers={f"h{i}": glow(c, 0.009) for i, c in enumerate(SCAN_COLOURS)}))

    def draw(step=0):
        if scan is not None:
            hits = _t(env.scene["height_scanner"].data.ray_hits_w)[0]
            hits = hits[torch.isfinite(hits).all(dim=1) & (hits[:, 2] < 0.45)]  # not the tops of the walls
            if len(hits):
                idx = (hits[:, 2] / SCAN_BIN).long().clamp(0, len(SCAN_COLOURS) - 1)
                scan.visualize(translations=hits + torch.tensor([0.0, 0.0, 0.012], device=hits.device), marker_indices=idx)
        if lidar is not None:
            hits = _t(env.scene["lidar"].data.ray_hits_w)[0]
            hits = hits[torch.isfinite(hits).all(dim=1)]
            if len(hits):
                lidar.visualize(translations=hits)
        if down is not None:
            if step % 5 == 0:  # a new scan about every 0.1 s
                hits = _t(env.scene["lidar_down"].data.ray_hits_w)[0]
                hits = hits[torch.isfinite(hits).all(dim=1)]
                # leave out what the body and the legs would hide: behind the head and under the trunk
                base = _t(env.scene["robot"].data.root_pos_w)[0]
                yaw = _yaw(_t(env.scene["robot"].data.root_quat_w))[0]
                d = hits[:, :2] - base[:2]
                x_b = torch.cos(yaw) * d[:, 0] + torch.sin(yaw) * d[:, 1]
                y_b = -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]
                trail.append(hits[(x_b > 0.12) | (y_b.abs() > 0.22)].clone())
                del trail[:-10]
            pts = torch.cat(trail) if trail else None
            if pts is not None and len(pts):
                idx = (pts[:, 2] / SCAN_BIN).long().clamp(0, len(SCAN_COLOURS) - 1)
                down.visualize(translations=pts + torch.tensor([0.0, 0.0, 0.008], device=pts.device), marker_indices=idx)

    return draw


class PovRecorder:
    """Head camera of robot 0 -> one clip, 25 frames a second: the colour picture with the obstacles marked,
    and the depth picture below it.

    The marks are the obstacles of assets/arena/objects_corridor.json (written by scenes/arena.py) projected
    into the picture and kept when the depth picture shows that they are not hidden: what a trained detector
    should give, not the output of one. The distance on a mark is read from the depth picture. A QR code is
    read from the colour picture by OpenCV when it is large enough; its text is shown only then.
    """

    COLOUR = {"pallet": (255, 176, 46), "rail": (64, 224, 255), "barrier": (196, 132, 255), "QR code": (96, 255, 128)}
    RANGE = {"pallet": 3.6, "rail": 2.4, "barrier": 6.0, "QR code": 6.0}  # m: farther ones are not marked
    NEAR, FAR = 0.25, 8.0  # m, range of the depth colours
    MAX_RAILS = 4
    EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]  # of a box

    def __init__(self, env, path):
        import cv2
        import matplotlib
        from PIL import ImageFont

        self.cv2, self.env = cv2, env
        name = "objects_corridor.json" if "corridor" in os.path.basename(CORRIDOR_USD) else "objects.json"
        with open(os.path.join(PROJECT, "assets", "arena", name)) as f:
            self.objects = [(o["label"], np.array(o["corners"])) for o in json.load(f)["objects"]]
        self.lut = (matplotlib.colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        self.qr = cv2.QRCodeDetector()
        self.qr_text = {}
        self.count = 0
        w, h = POV_SIZE
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{2 * h}", "-r", "25",
             "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)

    def frame(self):
        from PIL import Image, ImageDraw

        self.count += 1
        if self.count % 2:
            return
        cam = self.env.scene["front_cam"]
        rgb = np.ascontiguousarray(_t(cam.data.output["rgb"])[0, ..., :3].cpu().numpy())
        depth = _t(cam.data.output["distance_to_image_plane"])[0].squeeze(-1).cpu().numpy()
        depth = np.where(np.isfinite(depth), depth, 1e3)
        k = _t(cam.data.intrinsic_matrices)[0].cpu().numpy()
        pos = _t(cam.data.pos_w)[0].cpu().numpy()
        x, y, z, w = _t(cam.data.quat_w_ros)[0].cpu().numpy()  # camera axes in the world: x right, y down, z ahead
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        width, height = POV_SIZE
        marks = []

        def project(points):
            c = (points - pos) @ rot  # in the camera frame
            return c, k[0, 0] * c[:, 0] / c[:, 2].clip(1e-6) + k[0, 2], k[1, 1] * c[:, 1] / c[:, 2].clip(1e-6) + k[1, 2]

        for i, (label, corners) in enumerate(self.objects):
            # outline of the object: points along the edges of its box, so that an obstacle that is partly
            # behind the camera (a rail under the nose) still gets a frame around the part in view
            if len(corners) == 8:
                t = np.linspace(0.0, 1.0, 9)[:, None]
                outline = np.concatenate([corners[e0] + t * (corners[e1] - corners[e0]) for e0, e1 in self.EDGES])
                p00, p01, p10, p11 = corners[[1, 3, 5, 7]]  # the upper side
                samples = np.array([(1 - m) * (1 - n) * p00 + (1 - m) * n * p01 + m * (1 - n) * p10 + m * n * p11
                                    for m in np.linspace(0.06, 0.94, 12) for n in (0.3, 0.5, 0.7)])
            else:
                outline = corners
                centre = corners.mean(0)
                samples = np.array([centre] + [centre + 0.5 * (q - centre) for q in corners])
            c, u, v = project(outline)
            front = c[:, 2] > 0.15
            if front.sum() < 4 or (len(corners) != 8 and not front.all()):
                continue
            box = [u[front].min(), v[front].min(), u[front].max(), v[front].max()]
            seen = [max(box[0], 0), max(box[1], 0), min(box[2], width - 1), min(box[3], height - 1)]
            if seen[2] - seen[0] < 16 or seen[3] - seen[1] < 12:
                continue
            if (seen[2] - seen[0]) * (seen[3] - seen[1]) > 0.55 * width * height:
                continue  # fills the picture: the robot stands on it
            # not hidden: some points of its upper side are where the depth picture has a surface
            sc, su, sv = project(samples)
            dist, hits = None, []
            for pc, pu, pv in zip(sc, su.round().astype(int), sv.round().astype(int)):
                if pc[2] > 0.15 and 0 <= pu < width and 0 <= pv < height and abs(depth[pv, pu] - pc[2]) < 0.05 + 0.03 * pc[2]:
                    hits.append((pu, pv))
                    d = float(np.linalg.norm(pc))
                    dist = d if dist is None else min(dist, d)
            if dist is None or len(hits) < (2 if len(corners) == 8 else 1) or dist > self.RANGE[label]:
                continue
            # rails and pallets lie at any angle: outline them (as a segmentation would) instead of a wide box
            poly = anchor = None
            if label in ("rail", "pallet"):
                poly = self.cv2.convexHull(np.stack([u[front], v[front]], axis=1).astype(np.float32)).reshape(-1, 2)
                anchor = np.mean(hits, axis=0)
            text = f"{label} {dist:.1f} m"
            if label == "QR code":
                if seen[2] - seen[0] > 44 and self.count % 6 == 0:
                    m = 10
                    crop = rgb[max(int(seen[1]) - m, 0):int(seen[3]) + m, max(int(seen[0]) - m, 0):int(seen[2]) + m]
                    crop = self.cv2.resize(crop, None, fx=3, fy=3, interpolation=self.cv2.INTER_CUBIC)
                    decoded = self.qr.detectAndDecode(self.cv2.cvtColor(crop, self.cv2.COLOR_RGB2GRAY))[0]
                    if decoded:
                        self.qr_text[i] = (decoded, self.count)
                if i in self.qr_text and self.count - self.qr_text[i][1] < 50:
                    text = f"QR: {self.qr_text[i][0]}"
            marks.append((dist, label, seen, text, poly, anchor))
        marks.sort(key=lambda m: m[0])
        rails = [m for m in marks if m[1] == "rail"][:self.MAX_RAILS]  # the nearest ones: more is a tangle
        marks = [m for m in marks if m[1] != "rail" or any(m is r for r in rails)]
        picture = Image.fromarray(rgb).convert("RGBA")
        layer = Image.new("RGBA", picture.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for dist, label, box, text, poly, anchor in reversed(marks):  # far ones first
            colour = self.COLOUR[label]
            if poly is not None and len(poly) >= 3:
                ring = [(float(a), float(b)) for a, b in poly]
                draw.polygon(ring, fill=(*colour, 64))
                draw.line(ring + ring[:1], fill=(*colour, 255), width=4)
            else:
                draw.rectangle(box, outline=(*colour, 255), width=4)
        picture = Image.alpha_composite(picture, layer).convert("RGB")
        draw = ImageDraw.Draw(picture)
        taken = []  # label plates already drawn: the next one moves down until it is clear of them
        for dist, label, box, text, poly, anchor in marks:  # near ones choose their place first
            tw = draw.textlength(text, font=self.font)
            if anchor is not None:  # on the obstacle itself
                tx = min(max(anchor[0] - tw / 2 - 7, 0), width - tw - 14)
                ty = min(max(anchor[1] - 17, 0), height - 34)
            else:
                tx = min(max(box[0], 0), width - tw - 14)
                ty = box[1] - 36 if box[1] > 40 else box[1] + 4
            for _ in range(6):
                if not any(tx < r[2] and tx + tw + 14 > r[0] and ty < r[3] and ty + 34 > r[1] for r in taken):
                    break
                ty += 38
            taken.append((tx, ty, tx + tw + 14, ty + 34))
            draw.rectangle([tx, ty, tx + tw + 14, ty + 34], fill=self.COLOUR[label])
            draw.text((tx + 7, ty + 2), text, font=self.font, fill=(8, 14, 30))
        # depth colours on a log scale (near = warm): most of a course is within 2 m of the camera
        shade = 1.0 - np.clip(np.log(depth.clip(self.NEAR) / self.NEAR) / np.log(self.FAR / self.NEAR), 0.0, 1.0)
        both = np.concatenate([np.asarray(picture), self.lut[(shade * 255).astype(np.uint8)]])
        self.ffmpeg.stdin.write(both.tobytes())

    def close(self):
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        print(f"CORRIDOR head camera -> {POV_FILE}  (QR codes read: {sorted({t for t, _ in self.qr_text.values()})})")


def _run(step, *, dt, args_cli, env_cfg):
    env = _captured["env"]
    robot = env.scene["robot"]
    term = env.command_manager.get_term("base_velocity")
    route = torch.tensor(PLACES["route"], device=env.device, dtype=torch.float32)
    ends = PLACES["course_ends"]
    names = list(ends.keys())
    end_y = torch.tensor([ends[n] for n in names], device=env.device)
    n = env.num_envs
    wp_i = torch.full((n,), WP0, dtype=torch.long, device=env.device)
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    finished_t = torch.full((n,), float("nan"), device=env.device)
    best_y = torch.full((n,), -10.0, device=env.device)
    fell_at = torch.full((n,), float("nan"), device=env.device)
    trace = {"t": [], "root_pos": [], "root_quat": [], "joint_pos": [], "cmd": [], "scan": [], "wp": []}
    # recovery as in Nav2 (same numbers as the training command, corridor_train_cfg.py)
    anchor = _t(robot.data.root_pos_w)[:, :2] - env.scene.env_origins[:, :2]
    still_t = torch.zeros(n, device=env.device)
    backup_t = torch.zeros(n, device=env.device)
    backups = torch.zeros(n, dtype=torch.long, device=env.device)
    steps = int((TIME_LIMIT_S + LINGER_S) / dt)
    linger = int(LINGER_S / dt)
    draw = _markers(env)
    pov = PovRecorder(env, POV_FILE) if POV_FILE else None
    # route polyline from the start pose, cumulative arc length
    poly = torch.cat([torch.tensor([PLACES["start"][:2]], device=env.device, dtype=torch.float32), route])
    seg = poly[1:] - poly[:-1]
    seg_len = torch.linalg.norm(seg, dim=1)
    cum = torch.cat([torch.zeros(1, device=env.device), torch.cumsum(seg_len, 0)])
    total = float(cum[-1])
    s_prog = torch.zeros(n, device=env.device)

    def point_at(sv):
        sv = sv.clamp(0, total)
        k = torch.searchsorted(cum, sv, right=True).clamp(1, len(cum) - 1) - 1
        f = ((sv - cum[k]) / seg_len[k].clamp(min=1e-6)).unsqueeze(1)
        return poly[k] + f * seg[k]

    for i in range(steps):
        pos = _t(robot.data.root_pos_w)[:, :2] - env.scene.env_origins[:, :2]
        yaw = _yaw(_t(robot.data.root_quat_w))
        if FOLLOWER == "pp":
            # progress: projection on the polyline, only forward and at most 1.5 m ahead of the last one
            rel = pos.unsqueeze(1) - poly[:-1].unsqueeze(0)  # (n, segs, 2)
            f = ((rel * seg.unsqueeze(0)).sum(-1) / (seg_len**2).clamp(min=1e-6)).clamp(0, 1)
            proj = poly[:-1].unsqueeze(0) + f.unsqueeze(-1) * seg.unsqueeze(0)
            dist = torch.linalg.norm(pos.unsqueeze(1) - proj, dim=-1)
            s_cand = cum[:-1].unsqueeze(0) + f * seg_len.unsqueeze(0)
            window = (s_cand >= s_prog.unsqueeze(1) - 0.3) & (s_cand <= s_prog.unsqueeze(1) + 1.5)
            dist = torch.where(window, dist, torch.full_like(dist, 1e9))
            best = dist.argmin(1)
            s_new = s_cand.gather(1, best.unsqueeze(1)).squeeze(1)
            s_prog = torch.where(alive, torch.maximum(s_prog, s_new), s_prog)
            look = point_at(s_prog + LOOKAHEAD)
            delta = look - pos
            c, s = torch.cos(yaw), torch.sin(yaw)
            dx_b, dy_b = c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]
            alpha = torch.atan2(dy_b, dx_b)
            ld = torch.linalg.norm(delta, dim=1).clamp(min=0.2)
            vx = V_MAX * torch.clamp(torch.cos(alpha), min=0.0)  # slow down in sharp bends (regulation)
            vx = torch.where(alpha.abs() < 1.2, vx.clamp(min=0.25), vx)
            wz = (2.0 * vx * torch.sin(alpha) / ld).clamp(-YAW_MAX, YAW_MAX)
            wz = torch.where(alpha.abs() >= 1.2, YAW_MAX * torch.sign(alpha), wz)  # far off: turn on the spot
            vy = torch.zeros_like(vx)
            done = (s_prog >= total - 0.05) | (torch.linalg.norm(pos - poly[-1], dim=1) < 0.3)
            wp_i = torch.searchsorted(cum[1:], s_prog, right=True)
            cmd = torch.stack([vx, vy, wz], dim=1)
        else:
            cmd = None
        # advance waypoints
        if cmd is None:
            tgt = route[wp_i.clamp(max=len(route) - 1)]
            d = torch.linalg.norm(tgt - pos, dim=1)
            wp_i = torch.where((d < REACH) & alive, wp_i + 1, wp_i)
            tgt = route[wp_i.clamp(max=len(route) - 1)]
            delta = tgt - pos
            c, s = torch.cos(yaw), torch.sin(yaw)
            dx_b, dy_b = c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]
            err = torch.atan2(dy_b, dx_b)
            vx = V_MAX * torch.clamp(torch.cos(err), min=0.0) ** 2
            vx = torch.where(err.abs() < VX_MIN_ERR, vx.clamp(min=VX_MIN), vx)  # turn on an arc, not on the spot
            vy = torch.where(err.abs() < 0.6, (SIDE_GAIN * dy_b).clamp(-SIDE_MAX, SIDE_MAX), torch.zeros_like(dy_b))
            wz = (YAW_GAIN * err).clamp(-YAW_MAX, YAW_MAX)
            done = wp_i >= len(route)
            cmd = torch.stack([vx, vy, wz], dim=1)
        moved = torch.linalg.norm(pos - anchor, dim=1) > 0.08
        anchor = torch.where(moved.unsqueeze(1), pos, anchor)
        still_t = torch.where(moved, torch.zeros_like(still_t), still_t + dt)
        start = (still_t > 2.0) & (backup_t <= 0) & ~done
        backups += start.long()
        backup_t = torch.where(start, torch.full_like(backup_t, 1.0), backup_t - dt)
        still_t[start] = 0.0
        cmd[backup_t > 0] = torch.tensor([-0.3, 0.0, 0.0], device=env.device)
        cmd[done | ~alive] = 0.0
        term.vel_command_b[:] = cmd
        with torch.inference_mode():
            step()
        draw(i)
        if pov is not None:
            pov.frame()
        if NO_RESET:  # the same two conditions as the terminations of the task
            tilted = _t(robot.data.projected_gravity_b)[:, 2] > -math.cos(0.8)
            cf = env.scene["contact_forces"]
            base_id = cf.find_bodies("base")[0][0]
            hit = torch.linalg.norm(_t(cf.data.net_forces_w)[:, base_id], dim=-1) > 1.0
            fell = (tilted | hit) & alive
        else:
            fell = env.termination_manager.terminated & alive
        fell_at[fell] = (i + 1) * dt
        alive &= ~fell
        best_y = torch.where(alive, torch.maximum(best_y, pos[:, 1]), best_y)
        newly = done & alive & torch.isnan(finished_t)
        finished_t[newly] = (i + 1) * dt
        if TRACE:
            trace["t"].append((i + 1) * dt)
            trace["root_pos"].append(_t(robot.data.root_pos_w)[0].cpu().numpy())
            trace["root_quat"].append(_t(robot.data.root_quat_w)[0].cpu().numpy())
            trace["joint_pos"].append(_t(robot.data.joint_pos)[0].cpu().numpy())
            trace["cmd"].append(cmd[0].cpu().numpy())
            trace["wp"].append(int(wp_i[0]))
            trace.setdefault("all_xy", []).append(pos.cpu().numpy())
            trace.setdefault("all_yaw", []).append(yaw.cpu().numpy())
            trace.setdefault("all_wp", []).append(wp_i.cpu().numpy())
            cf = env.scene["contact_forces"]
            trace.setdefault("contact", []).append(torch.linalg.norm(_t(cf.data.net_forces_w)[0], dim=-1).cpu().numpy())
            trace.setdefault("body_pos", []).append(_t(robot.data.body_pos_w)[0].cpu().numpy())
            if "height_scanner" in env.scene.keys():
                trace["scan"].append(_t(env.scene["height_scanner"].data.ray_hits_w)[0].cpu().numpy())
        if (~alive | ~torch.isnan(finished_t)).all():
            linger -= 1
            if linger < 0:
                break
    if pov is not None:
        pov.close()
    # report
    print(f"CORRIDOR policy={POLICY} robots={n} v_max={V_MAX} limit={TIME_LIMIT_S:.0f}s")
    passed = {k: 0 for k in names}
    for r in range(n):
        got = [k for k, y in zip(names, end_y.tolist()) if best_y[r] >= y - 0.05]
        for k in got:
            passed[k] += 1
        if not torch.isnan(finished_t[r]):
            status = f"FINISHED in {finished_t[r]:.1f} s"
        elif not alive[r]:
            status = f"FELL at {fell_at[r]:.1f} s"
        else:
            status = "STUCK (time out)"
        print(f"CORRIDOR robot {r:2d}: {status:22s} furthest y {best_y[r]:5.2f} m  backups {int(backups[r]):2d}  courses done: {', '.join(got) or '-'}")
    print("CORRIDOR summary: " + ", ".join(f"{k} {v}/{n}" for k, v in passed.items())
          + f", whole corridor {int((~torch.isnan(finished_t)).sum())}/{n}")
    if TRACE:
        np.savez_compressed(TRACE, **{k: np.asarray(v) for k, v in trace.items() if len(v)},
                            joint_names=np.array(robot.joint_names), body_names=np.array(robot.body_names),
                            contact_names=np.array(env.scene["contact_forces"].body_names), dt=dt)
        print(f"CORRIDOR trace of robot 0 -> {TRACE}")


play_rsl_rl.create_rsl_rl_runner = _capture_env
play_rsl_rl.run_playback = _run

if __name__ == "__main__":
    raise SystemExit(run_play_cli())
