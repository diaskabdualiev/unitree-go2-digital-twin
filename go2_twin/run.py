"""Go2 digital twin: a Go2 in Isaac Lab / Isaac Sim that is driven over DDS like the real robot.

The simulator listens to motor commands on rt/lowcmd and publishes rt/lowstate, so Unitree's
controller (go2_ctrl) can drive it unchanged. Run from the IsaacLab folder:

    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run python ../go2_twin/run.py --viz kit
    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run python ../go2_twin/run.py --viz kit --scene warehouse

then start the controller in another terminal:

    cd ../third_party/unitree_rl_lab/deploy/robots/go2/build && ./go2_ctrl --network lo

Walk through a scene without the robot: add --no_robot.
Start somewhere else: --spawn "x,y,heading_deg".
Options: --scene flat|warehouse|hospital|sdu|hub|arena|corridor, --engine physx|newton, --domain N (controller side: GO2_DDS_DOMAIN=N).

Physics runs on PhysX on the CPU by default: one robot then steps well inside real time. Newton
(the engine the policy was trained on) needs about 5 ms per step for a single robot, which is the
whole real-time budget.
"""

import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(PROJECT, "go2_lab", "source", "unitree_rl_lab"))
os.environ.setdefault("UNITREE_MODEL_DIR", os.path.join(PROJECT, "third_party", "unitree_model"))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description="Go2 digital twin driven over DDS (rt/lowcmd, rt/lowstate).")
parser.add_argument("--scene", choices=["flat", "warehouse", "hospital", "sdu", "hub", "arena", "corridor"], default="flat", help="World the robot is placed in.")
parser.add_argument("--engine", choices=["physx", "newton"], default="physx", help="Physics engine.")
parser.add_argument("--domain", type=int, default=0, help="DDS domain id (the real robot and go2_ctrl use 0).")
parser.add_argument("--interface", type=str, default="lo", help="Network interface for DDS.")
parser.add_argument("--duration", type=float, default=0.0, help="Stop after this many simulated seconds (0 = never).")
parser.add_argument("--hold_pose", action="store_true", help="Debug: ignore DDS and hold the standing pose with a PD.")
parser.add_argument(
    "--render_quality", choices=["fast", "full"], default="fast",
    help="fast: no reflections / global illumination / ambient occlusion, DLSS performance. full: Isaac Sim defaults.",
)  # fmt: skip
parser.add_argument(
    "--camera", choices=["chase", "free", "top"], default="chase",
    help="chase: the camera follows the robot from behind and above, like in a racing game. free: move it yourself. "
    "top: fixed, straight down over the building (GO2_TOP_EYE=x,y,height, default 16,12,42).",
)  # fmt: skip
parser.add_argument(
    "--lidar", choices=["xt16", "xt32", "none"], default="xt16",
    help="Lidar on the robot's back: Hesai XT16 (the external lidar Unitree sells for the Go2) or XT32; none = off.",
)  # fmt: skip
parser.add_argument("--lidar_points", action=argparse.BooleanOptionalAction, default=True,
                    help="Draw the lidar hit points in the viewport.")
parser.add_argument("--cargo", action=argparse.BooleanOptionalAction, default=True,
                    help="hub scene: an open box behind the lidar; the parcel in it is shown while the file "
                    "--parcel_flag exists (go2_nav/delivery.py writes it at the pickup bay and removes it in the room).")
parser.add_argument("--parcel_flag", default="/tmp/go2_parcel", help="See --cargo.")
parser.add_argument("--goods", action="store_true",
                    help="hub scene: the order in the box is a cola can and a sandwich instead of a cardboard parcel (looks only).")
parser.add_argument("--record_res", default="", help="With --record: viewport render resolution, e.g. 1920x1080.")
parser.add_argument("--record", default="", help="Save viewport frames to this folder (frame_00000.png, ...), "
                    "one per 1/--record_fps simulated seconds; make a video with ffmpeg -framerate <fps>.")
parser.add_argument("--record_fps", type=float, default=25.0, help="See --record.")
parser.add_argument("--render_every", type=int, default=4, help="Render one frame per this many physics steps.")
parser.add_argument("--no_robot", action="store_true",
                    help="Walk-through: load only the scene, no robot, no DDS; free camera at eye height.")
parser.add_argument(
    "--light", choices=["auto", "scene", "camera"], default="auto",
    help="scene: the lights of the scene file. camera: a headlamp that follows the camera (flat, but never dark). "
         "auto: scene.",
)  # fmt: skip
parser.add_argument("--spawn", type=str, default="",
                    help="Start pose x,y,heading_deg[,floor_height] [m, deg] instead of the default of the scene. "
                         "Hospital: 8.96,9.5,90 is in front of the main staircase (steps of 20 cm).")
parser.add_argument("--shot", type=str, default="", help="With --no_robot: save one viewport frame to this PNG and exit.")
add_launcher_args(parser)
parser.set_defaults(device="cpu")
args_cli = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from bridge import SDK_JOINT_NAMES, Go2Dds  # noqa: E402
from unitree_rl_lab.assets.robots.unitree import UNITREE_GO2_CFG  # noqa: E402

PHYSICS_DT = 0.005  # 200 Hz, the same step the policy was trained with
GRAVITY = 9.81
PASSIVE_DAMPING = 2.0  # joint damping while no controller is connected [N*m*s/rad]

# Chase camera: where it sits relative to the robot, and how quickly it catches up.
CHASE_BACK = 2.2  # distance behind the robot [m]
CHASE_UP = 0.7  # height above the robot [m]
CHASE_PITCH_DEG = 6.5  # how far below the horizon the camera looks [deg]; larger = more floor, smaller = further ahead
CHASE_WALL_MARGIN = 0.25  # the camera stays this far in front of a wall that would hide the robot [m]
CHASE_MIN_DIST = 0.35  # and never comes closer to the robot than this [m]
CHASE_RAY_UP = 0.30  # the line of sight is checked from this height above the robot's base [m]
CHASE_SMOOTHING = 0.12  # share of the remaining distance covered per rendered frame (1 = rigid)

# Torque-speed curve of the Go2 motor, same numbers as the training actuator model (UnitreeActuatorCfg_Go2HV).
TORQUE_SAME_DIR = 20.2  # peak torque when torque and speed have the same sign [N*m]
TORQUE_OPP_DIR = 23.4  # peak torque when they have opposite signs [N*m]
SPEED_KNEE = 13.5  # speed up to which full torque is available [rad/s]
SPEED_NO_LOAD = 30.0  # speed at which available torque drops to zero [rad/s]


WAREHOUSE_USD = os.path.join(
    PROJECT, "assets", "Assets", "Isaac", "6.2", "Isaac", "Environments", "Simple_Warehouse",
    "warehouse_multiple_shelves.usd",
)  # fmt: skip
HOSPITAL_USD = os.path.join(
    PROJECT, "assets", "Assets", "Isaac", "6.2", "Isaac", "Environments", "Hospital", "hospital.usd"
)
# One zone of the SDU campus as plain walls, made by scenes/blockout.py from the plan of the SDU model:
# the row of small rooms with the SDU store, the atrium in front of it and the first wing of classrooms.
SDU_USD = os.path.join(PROJECT, "assets", "sdu", "sdu_zone1.usdc")
# Delivery scene made of plain shapes by scenes/hub.py: shop with a pickup bay, wide hall, lounge, four rooms.
# Named places (pickup bay, room pads, home) are in assets/hub/places.json.
HUB_USD = os.path.join(PROJECT, "assets", "hub", "hub.usdc")
# Three competition obstacle courses (K-rails, pallets, tiles) made by scenes/arena.py; starts in assets/arena/places.json.
ARENA_USD = os.path.join(PROJECT, "assets", "arena", "arena.usdc")
# The same courses end to end, pallets -> krails -> tiles (scenes/arena.py --layout corridor); route in corridor.json.
CORRIDOR_USD = os.path.join(PROJECT, "assets", "arena", "corridor.usdc")
# Prim the scene file is loaded under; the lidar rays are cast against it.
WORLD_PRIM = {"flat": "/World/ground", "warehouse": "/World/Warehouse", "hospital": "/World/Hospital", "sdu": "/World/SDU", "hub": "/World/Hub", "arena": "/World/Arena", "corridor": "/World/Corridor"}
# Where the robot starts: (x, y) [m] and heading as a quaternion (x, y, z, w).
# In the warehouse this is the aisle between the middle and the right shelf rows, facing along it.
SPAWN = {
    "flat": ((0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    "warehouse": ((4.0, 0.0), (0.0, 0.0, 0.7071068, 0.7071068)),
    # the long main corridor of the hospital (the scene is about 77 x 42 m), facing along +x
    "hospital": ((-19.5, 10.5), (0.0, 0.0, 0.0, 1.0)),
    # in the atrium in front of the door of the SDU store, facing east (towards the classroom wing)
    "sdu": ((-132.0, -52.0), (0.0, 0.0, 0.0, 1.0)),
    # on the home pad at the west end of the hall, facing east along it
    "hub": ((1.8, 11.0), (0.0, 0.0, 0.0, 1.0)),
    # on the concrete in front of the way into the K-rails course, facing into it (+y)
    "arena": ((1.913, -0.8), (0.0, 0.0, 0.7071068, 0.7071068)),
    # in front of the way into the pallet course, the first of the corridor, facing along it (+y)
    "corridor": ((-0.68, -0.8), (0.0, 0.0, 0.7071068, 0.7071068)),
}
# Height of the floor at the start [m], where it is not 0 (set by the 4th value of --spawn).
SPAWN_FLOOR = {}


# Rotating lidars, modelled with ray casting against the scene geometry (no RTX rendering involved).
# Beam layout, spin rate and range follow the Hesai data: XT16 = 16 beams 2 deg apart, XT32 = 32 beams
# from -16 to +15 deg (the Hesai_XT32_SD10 config shipped with Isaac Sim); both spin at 10 Hz.
# The real sensors fire 2000 times per revolution (0.18 deg); 0.36 deg is used here to halve the ray count.
LIDAR_MODELS = {
    "xt16": dict(channels=16, vertical_fov_range=(-15.0, 15.0), horizontal_res=0.36, max_distance=120.0),
    "xt32": dict(channels=32, vertical_fov_range=(-16.0, 15.0), horizontal_res=0.36, max_distance=120.0),
}
LIDAR_RATE_HZ = 10.0
RESET_BACK_S = 2.0  # key R puts the robot where it stood upright this long before it started to fall [s]
UPRIGHT_TILT_DEG = 25.0  # the robot counts as upright below this tilt
ODOM_EVERY = 4  # publish odometry every this many physics steps (50 Hz)
# Where the lidar sits, in the base frame [m]: the optical centre of a Hesai XT16 on a Go2 EDU Plus, as
# calibrated on a real robot by the open project gkgk0119gmail-arch/Unitree-Go2-EDU-Plus ("hesai_lidar" in
# "base_link": 0.1454, 0, 0.1331, checked against the floor height). It is on the expansion dock, at the
# front of the back, just behind the neck. On the real robot the sensor frame is also turned +90 deg about
# z (cable direction); here the sensor frame is kept parallel to the body.
LIDAR_MOUNT = (0.1454, 0.0, 0.1331)
# Looks only. The housing is NVIDIA's Hesai XT-32 model from the Isaac Sim assets; XT16 and XT32 share
# one housing. Its origin is the optical centre. The dock plate is a plain box (no official model found):
# the top of the trunk is at z = 0.057 and the plate is about 2.5 cm thick.
LIDAR_USD = os.path.join(
    PROJECT, "assets", "Assets", "Isaac", "6.2", "Isaac", "Sensors", "HESAI", "XT32_SD10", "HESAI_XT32_SD10.usd"
)
DOCK_SIZE = (0.30, 0.11, 0.025)
DOCK_POS = (0.02, 0.0, 0.057 + 0.0125)
LIDAR_RANGE_NOISE = 0.02  # std of the range error [m], from the Hesai accuracy figure


if args_cli.spawn:
    _x, _y, _yaw, *_floor = (float(v) for v in args_cli.spawn.split(","))
    SPAWN_FLOOR[args_cli.scene] = _floor[0] if _floor else 0.0
    SPAWN[args_cli.scene] = ((_x, _y), (0.0, 0.0, math.sin(math.radians(_yaw) / 2), math.cos(math.radians(_yaw) / 2)))


def _lidar_cfg():
    if args_cli.lidar == "none":
        return None
    model = LIDAR_MODELS[args_cli.lidar]
    world = WORLD_PRIM[args_cli.scene]
    return MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=LIDAR_MOUNT),
        ray_alignment="base",  # the sensor is bolted to the body: it pitches and rolls with it
        pattern_cfg=patterns.LidarPatternCfg(
            channels=model["channels"],
            vertical_fov_range=model["vertical_fov_range"],
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=model["horizontal_res"],
        ),
        max_distance=model["max_distance"],
        update_period=1.0 / LIDAR_RATE_HZ,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr=world, merge_prim_meshes=True, track_mesh_transforms=False)
        ],
        debug_vis=args_cli.lidar_points,
    )


def _lidar_visuals():
    """Dock plate and lidar housing drawn on the robot's back. Looks only: no mass, no collisions."""
    if args_cli.lidar == "none":
        return None, None
    dock = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/dock_visual",
        spawn=sim_utils.CuboidCfg(
            size=DOCK_SIZE, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.57, 0.6), roughness=0.5)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=DOCK_POS),
    )
    housing = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/lidar_visual",
        spawn=sim_utils.UsdFileCfg(usd_path=LIDAR_USD),
        init_state=AssetBaseCfg.InitialStateCfg(pos=LIDAR_MOUNT),
    )
    return dock, housing


# Looks only: an open box for the orders on the back, behind the lidar, and a parcel in it. In the base frame:
# it stands on the dock plate (top at z = 0.082) and stays below the lidar's optical centre (z = 0.133), so it
# does not hide the sensor's horizontal rays. That leaves about 5 cm of height, not 14: a tray-like box.
CARGO_FLOOR = DOCK_POS[2] + DOCK_SIZE[2] / 2  # 0.082
CARGO_LEN, CARGO_WID, CARGO_TOP = 0.28, 0.20, 0.13  # outer size [m]; top edge height in the base frame
CARGO_X = 0.08 - CARGO_LEN / 2  # front wall at x = 0.08, 1.5 cm behind the lidar housing
CARGO_WALL = 0.008
PARCEL_SIZE = (0.20, 0.14, CARGO_TOP - CARGO_FLOOR - CARGO_WALL - 0.002)


GOODS_EXTRA = ("cargo_g1", "cargo_g2", "cargo_g3", "cargo_g4")


def _cargo_visuals():
    """Open box on the robot's back and a parcel in it (prims .../cargo_* under the base). No mass, no collisions."""
    if not args_cli.cargo:
        return (None,) * (6 + len(GOODS_EXTRA))
    h = CARGO_TOP - CARGO_FLOOR
    box = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.45, 0.08), roughness=0.6)
    card = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.53, 0.33), roughness=0.9)
    parts = [
        ("cargo_floor", (CARGO_LEN, CARGO_WID, CARGO_WALL), (CARGO_X, 0.0, CARGO_FLOOR + CARGO_WALL / 2), box),
        ("cargo_front", (CARGO_WALL, CARGO_WID, h), (CARGO_X + (CARGO_LEN - CARGO_WALL) / 2, 0.0, CARGO_FLOOR + h / 2), box),
        ("cargo_back", (CARGO_WALL, CARGO_WID, h), (CARGO_X - (CARGO_LEN - CARGO_WALL) / 2, 0.0, CARGO_FLOOR + h / 2), box),
        ("cargo_left", (CARGO_LEN, CARGO_WALL, h), (CARGO_X, (CARGO_WID - CARGO_WALL) / 2, CARGO_FLOOR + h / 2), box),
        ("cargo_right", (CARGO_LEN, CARGO_WALL, h), (CARGO_X, -(CARGO_WID - CARGO_WALL) / 2, CARGO_FLOOR + h / 2), box),
        ("cargo_parcel", PARCEL_SIZE, (CARGO_X, 0.0, CARGO_FLOOR + CARGO_WALL + PARCEL_SIZE[2] / 2), card),
    ]
    cfgs = [
        AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base/" + name,
            spawn=sim_utils.CuboidCfg(size=size, visual_material=mat),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        )
        for name, size, pos, mat in parts
    ]
    if not args_cli.goods:
        return tuple(cfgs) + (None,) * len(GOODS_EXTRA)
    # the order as goods: a cola can lying across the box (front) and a sandwich (back); the can is the
    # "cargo_parcel" prim, the rest are cargo_g*; all of them are shown and hidden together
    inner = CARGO_FLOOR + CARGO_WALL
    red = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.03, 0.06), roughness=0.3, metallic=0.4)
    white = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.95), roughness=0.4, metallic=0.2)
    bread = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.86, 0.64, 0.36), roughness=0.9)
    crust = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.80, 0.55, 0.28), roughness=0.9)
    leaf = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.68, 0.18), roughness=0.8)
    can_x, can_r = 0.025, 0.033
    sw_x, sw = -0.105, 0.13
    cfgs[-1] = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/cargo_parcel",
        spawn=sim_utils.CylinderCfg(radius=can_r, height=0.122, axis="Y", visual_material=red),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(can_x, 0.0, inner + can_r)),
    )
    extra = [
        ("cargo_g1", sim_utils.CylinderCfg(radius=can_r + 0.0006, height=0.035, axis="Y", visual_material=white),
         (can_x, 0.0, inner + can_r)),
        ("cargo_g2", sim_utils.CuboidCfg(size=(sw, sw, 0.014), visual_material=bread), (sw_x, 0.0, inner + 0.007)),
        ("cargo_g3", sim_utils.CuboidCfg(size=(sw + 0.008, sw + 0.008, 0.010), visual_material=leaf), (sw_x, 0.0, inner + 0.019)),
        ("cargo_g4", sim_utils.CuboidCfg(size=(sw, sw, 0.016), visual_material=crust), (sw_x, 0.0, inner + 0.032)),
    ]
    return tuple(cfgs) + tuple(
        AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Robot/base/" + n, spawn=sp, init_state=AssetBaseCfg.InitialStateCfg(pos=pos))
        for n, sp, pos in extra
    )


def _robot_cfg() -> ArticulationCfg:
    (x, y), rot = SPAWN[args_cli.scene]
    floor = SPAWN_FLOOR.get(args_cli.scene, 0.0)
    if args_cli.hold_pose:
        # debug: start standing
        init_state = replace(UNITREE_GO2_CFG.init_state, pos=(x, y, 0.4 + floor), rot=rot)
    else:
        # Start lying on the belly with folded legs, like the real robot before it is told to stand
        # (and like unitree_mujoco). Dropping a limp robot from standing height can roll it onto its side.
        init_state = ArticulationCfg.InitialStateCfg(
            pos=(x, y, 0.12 + floor),
            rot=rot,
            joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 1.36, ".*_calf_joint": -2.65},
            joint_vel={".*": 0.0},
        )
    return replace(
        UNITREE_GO2_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=init_state,
        # The motors are torque sources here: the PD law arrives from the controller over DDS and is
        # evaluated in this script every physics step, so the simulator-side gains are zero.
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[".*"], stiffness=0.0, damping=0.0, armature=0.01, friction=0.01
            )
        },
    )


@configclass
class FlatSceneCfg(InteractiveSceneCfg):
    """Flat ground, a light and one Go2."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()


@configclass
class WarehouseSceneCfg(InteractiveSceneCfg):
    """The Simple Warehouse scene from the Isaac Sim assets (floor, shelves, its own lamps) and one Go2."""

    warehouse = AssetBaseCfg(prim_path="/World/Warehouse", spawn=sim_utils.UsdFileCfg(usd_path=WAREHOUSE_USD))
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=300.0))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()


@configclass
class HospitalSceneCfg(InteractiveSceneCfg):
    """The Hospital scene from the Isaac Sim assets (corridors, rooms, furniture, its own lamps) and one Go2."""

    hospital = AssetBaseCfg(prim_path="/World/Hospital", spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()


@configclass
class SduSceneCfg(InteractiveSceneCfg):
    """One zone of the SDU campus (plain walls, flat floor, its own sky and sun) and one Go2."""

    sdu = AssetBaseCfg(prim_path="/World/SDU", spawn=sim_utils.UsdFileCfg(usd_path=SDU_USD))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()


@configclass
class HubSceneCfg(InteractiveSceneCfg):
    """The delivery scene (shop, corridor, lounge, rooms; its own sky and sun) and one Go2."""

    hub = AssetBaseCfg(prim_path="/World/Hub", spawn=sim_utils.UsdFileCfg(usd_path=HUB_USD))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()
    cargo_floor, cargo_front, cargo_back, cargo_left, cargo_right, cargo_parcel, cargo_g1, cargo_g2, cargo_g3, cargo_g4 = (
        _cargo_visuals()
    )


@configclass
class ArenaSceneCfg(InteractiveSceneCfg):
    """The competition obstacle courses (K-rails, pallets, tiles; its own sky and sun) and one Go2."""

    arena = AssetBaseCfg(prim_path="/World/Arena", spawn=sim_utils.UsdFileCfg(usd_path=ARENA_USD))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()


@configclass
class CorridorSceneCfg(InteractiveSceneCfg):
    """The three competition courses end to end in one corridor (its own sky and sun) and one Go2."""

    corridor = AssetBaseCfg(prim_path="/World/Corridor", spawn=sim_utils.UsdFileCfg(usd_path=CORRIDOR_USD))
    robot: ArticulationCfg = _robot_cfg()
    lidar = _lidar_cfg()
    lidar_dock, lidar_housing = _lidar_visuals()


def physics_cfg():
    if args_cli.engine == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        # same solver settings as the training task (go2_lab)
        return NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=80, nconmax=32, cone="pyramidal", impratio=1, integrator="implicitfast"),
            num_substeps=1,
            debug_mode=False,
        )
    from isaaclab_physx.physics import PhysxCfg

    return PhysxCfg()


# RTX settings switched off (or lowered) by --render_quality fast. Ray-traced reflections and
# indirect light are the expensive parts of a frame; the robot does not need them.
FAST_RENDER_SETTINGS = {
    "/rtx/reflections/enabled": False,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/ambientOcclusion/enabled": False,
    "/rtx/translucency/enabled": False,
    "/rtx/directLighting/sampledLighting/samplesPerPixel": 1,
    "/rtx/post/dlss/execMode": 0,  # DLSS "performance": render fewer pixels and upscale
}


HOSPITAL_SKY = os.path.join(os.path.dirname(os.path.dirname(HOSPITAL_USD)), "Skies", "Cloudy", "abandoned_parking_4k.hdr")
# The hospital has no lamps in its corridors (only four point lights at the drinks machines): it is lit by
# the sky through the windows and by light bouncing off the walls. So it needs indirect light switched on
# even in the fast render mode, otherwise everything away from a window is black.
INDIRECT_LIGHT_SCENES = {"hospital"}


def fix_hospital_sky(sim: SimulationContext) -> None:
    """The hospital file names its sky texture in the old attribute (texture:file), which the renderer
    no longer reads; copy it to inputs:texture:file. The sky file sits next to the scene, in Skies/."""
    from pxr import Sdf

    prim = sim.stage.GetPrimAtPath(WORLD_PRIM["hospital"] + "/DomeLight")
    if not prim.IsValid() or not os.path.exists(HOSPITAL_SKY):
        print(f"[go2_twin] WARNING hospital sky not set (prim={prim.IsValid()}, file={os.path.exists(HOSPITAL_SKY)})")
        return
    prim.CreateAttribute("inputs:texture:file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(HOSPITAL_SKY))
    prim.CreateAttribute("inputs:texture:format", Sdf.ValueTypeNames.Token).Set("latlong")
    if os.environ.get("GO2_SKY_INTENSITY"):
        prim.GetAttribute("inputs:intensity").Set(float(os.environ["GO2_SKY_INTENSITY"]))


# Ceiling lamps of the hospital. The scene file has the lamp panels (104 "Light_test" panels of 0.9 m and
# 49 small "Geo_M_Light2" spots) but they are only glowing textures: they emit no light without path
# tracing. A real light source is put right under each of them.
LAMP_PANEL_INTENSITY = float(os.environ.get("GO2_LAMP", 25000.0))
LAMP_SPOT_INTENSITY = float(os.environ.get("GO2_SPOT", 150000.0))


def add_hospital_lamps(sim: SimulationContext) -> int:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    stage = sim.stage
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    UsdGeom.Scope.Define(stage, "/World/HospitalLamps")
    count = 0
    for prim in stage.GetPrimAtPath(WORLD_PRIM["hospital"]).GetChildren():
        name = prim.GetName()
        if name.startswith("Light_test"):
            intensity = LAMP_PANEL_INTENSITY
        elif name.startswith("Geo_M_Light2"):
            intensity = LAMP_SPOT_INTENSITY
        else:
            continue
        box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = box.GetMin(), box.GetMax()
        lamp = UsdLux.RectLight.Define(stage, f"/World/HospitalLamps/{name}")  # shines down (-z)
        lamp.CreateWidthAttr(hi[0] - lo[0])
        lamp.CreateHeightAttr(hi[1] - lo[1])
        lamp.CreateIntensityAttr(intensity)
        lamp.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] - 0.01))
        count += 1
    print(f"[go2_twin] hospital: {count} ceiling lamps added", flush=True)
    return count


def apply_render_quality() -> None:
    try:
        import carb
    except ImportError:  # no Isaac Sim window (e.g. Newton without --viz kit): nothing to tune
        return
    settings = carb.settings.get_settings()
    if args_cli.render_quality == "fast":
        for key, value in FAST_RENDER_SETTINGS.items():
            settings.set(key, value)
    if args_cli.scene in INDIRECT_LIGHT_SCENES and os.environ.get("GO2_GI", "1") == "1":
        settings.set("/rtx/indirectDiffuse/enabled", True)
        settings.set("/rtx/ambientOcclusion/enabled", True)
    if args_cli.light == "camera":
        settings.set("/rtx/useViewLightingMode", True)  # the viewport's "Camera Light" mode


class ChaseCamera:
    """Keeps the viewport camera behind and above the robot, turning with its heading."""

    def __init__(self, sim: SimulationContext):
        self._sim = sim
        self._eye = None
        self.pulled_in = 0  # frames in which a wall was in the way
        try:  # line-of-sight test against the collision shapes; PhysX only
            import omni.physx

            self._query = omni.physx.get_physx_scene_query_interface() if args_cli.engine == "physx" else None
        except ImportError:
            self._query = None

    def _clear_of_walls(self, base, eye):
        """Pull the camera towards the robot when a wall or a door stands between them."""
        if self._query is None:
            return eye
        origin = (base[0], base[1], base[2] + CHASE_RAY_UP)
        ray = tuple(e - o for e, o in zip(eye, origin))
        length = math.sqrt(sum(r * r for r in ray))
        if length < 1e-3:
            return eye
        direction = tuple(r / length for r in ray)
        hit = self._query.raycast_closest(origin, direction, length + CHASE_WALL_MARGIN)
        if not hit["hit"]:
            return eye
        self.pulled_in += 1
        dist = max(hit["distance"] - CHASE_WALL_MARGIN, CHASE_MIN_DIST)
        return tuple(o + d * dist for o, d in zip(origin, direction))

    def update(self, pos_w: torch.Tensor, quat_xyzw: torch.Tensor) -> None:
        x, y, z, w = (float(v) for v in quat_xyzw)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        px, py, pz = (float(v) for v in pos_w)
        goal = (px - CHASE_BACK * math.cos(yaw), py - CHASE_BACK * math.sin(yaw), pz + CHASE_UP)
        if self._eye is None:
            self._eye = goal
        else:  # ease towards the goal so that the view does not shake with every step of the gait
            self._eye = tuple(e + CHASE_SMOOTHING * (g - e) for e, g in zip(self._eye, goal))
        self._eye = self._clear_of_walls((px, py, pz), self._eye)
        # look along the robot's heading, tilted down by CHASE_PITCH_DEG
        pitch = math.radians(CHASE_PITCH_DEG)
        ex, ey, ez = self._eye
        target = (
            ex + 5.0 * math.cos(pitch) * math.cos(yaw),
            ey + 5.0 * math.cos(pitch) * math.sin(yaw),
            ez - 5.0 * math.sin(pitch),
        )
        self._sim.set_camera_view(self._eye, target)


def lidar_cloud(lidar, base_pos_w, base_quat_xyzw, quat_apply, quat_apply_inverse) -> torch.Tensor:
    """Points of the newest lidar revolution in the sensor frame, shape (N, 3) [m]. Misses are dropped.

    The sensor frame sits at LIDAR_MOUNT on the body and is parallel to it. Its pose is computed here
    from the body pose: the ray caster's own ``data.pos_w`` is the pose of the body frame it is attached
    to, without the mounting offset, although the rays do start at the offset point.
    """
    hits_w = lidar.data.ray_hits_w.torch[0]
    origin_w = base_pos_w + quat_apply(base_quat_xyzw, torch.tensor(LIDAR_MOUNT, device=hits_w.device))
    valid = torch.isfinite(hits_w).all(dim=1)
    points = quat_apply_inverse(base_quat_xyzw.expand(int(valid.sum()), 4), hits_w[valid] - origin_w)
    ranges = points.norm(dim=1, keepdim=True).clamp(min=1e-6)
    noisy = ranges + LIDAR_RANGE_NOISE * torch.randn_like(ranges)  # error along the beam
    return points * (noisy / ranges)


def disable_builtin_sensor_prims(sim: SimulationContext) -> None:
    """NVIDIA's Hesai model carries a ray-traced (RTX) lidar prim. Only its housing is wanted here: the
    scan comes from ray casting, which costs nothing on the GPU. So that sensor prim is switched off."""
    if args_cli.lidar == "none":
        return
    for prim in sim.stage.Traverse():
        if prim.GetTypeName() == "OmniLidar":
            prim.SetActive(False)


def motor_torque_limit(torque: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """Clip torque with the motor's torque-speed curve."""
    limit = torch.where(speed * torque > 0, TORQUE_SAME_DIR, TORQUE_OPP_DIR)
    fade = (limit - limit / (SPEED_NO_LOAD - SPEED_KNEE) * (speed.abs() - SPEED_KNEE)).clamp(min=0.0)
    limit = torch.where(speed.abs() < SPEED_KNEE, limit, fade)
    return torch.maximum(torch.minimum(torque, limit), -limit)


def run(sim: SimulationContext, scene) -> None:
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    robot = scene["robot"]
    device = robot.data.joint_pos.torch.device
    joint_names = list(robot.data.joint_names)
    # sim joint index of every SDK motor
    sdk_to_sim = torch.tensor([joint_names.index(name) for name in SDK_JOINT_NAMES], device=device)
    dt = sim.get_physics_dt()

    # Put the robot into its configured start pose. Outside of an RL environment nothing does this
    # automatically: without it the robot starts in whatever pose the USD file was saved in.
    root_pose = robot.data.default_root_pose.torch.clone()
    root_pose[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim_index(root_pose=root_pose)
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
    robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
    robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
    scene.reset()
    scene.update(dt)

    dds = Go2Dds(args_cli.domain, args_cli.interface)
    print(
        f"[go2_twin] READY scene={args_cli.scene} physics={args_cli.engine} dt={dt} "
        f"domain={args_cli.domain} device={device}",
        flush=True,
    )

    chase = ChaseCamera(sim) if args_cli.camera == "chase" else None
    if args_cli.camera == "top":
        tx, ty, th = (float(v) for v in os.environ.get("GO2_TOP_EYE", "16,12,42").split(","))
        sim.set_camera_view([tx, ty - 0.001, th], [tx, ty, 0.0])  # straight down, x to the right
    lidar = scene["lidar"] if args_cli.lidar != "none" else None
    lidar_stamp = -1.0
    lidar_info = ""
    efforts = torch.zeros(1, len(joint_names), device=device)
    # standing pose in SDK order (hip, thigh, calf for FR, FL, RR, RL), as in the training config
    stand_pose = torch.tensor([-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5], device=device)
    prev_vel_w = torch.zeros(3, device=device)
    upright_poses = []  # (sim time, root pose) while the robot was upright, newest last
    sim_time = 0.0
    step = 0
    wall_start = time.perf_counter()
    log_wall, log_sim, resyncs, frames = wall_start, 0.0, 0, 0
    parcel = None  # the parcel in the box on the back (hub scene): shown while args_cli.parcel_flag exists
    if args_cli.scene == "hub" and args_cli.cargo:
        from pxr import UsdGeom

        parcel = [
            UsdGeom.Imageable(prim)
            for prim in (sim.stage.GetPrimAtPath(f"/World/envs/env_0/Robot/base/{n}") for n in ("cargo_parcel",) + GOODS_EXTRA)
            if prim.IsValid()
        ] or None
    parcel_shown = None
    record_next, record_n = 0.0, 0
    if args_cli.record:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        os.makedirs(args_cli.record, exist_ok=True)
        viewport = get_active_viewport()
        record_res = tuple(int(v) for v in args_cli.record_res.split("x")) if args_cli.record_res else None
        if record_res:  # a fixed texture size instead of the window size
            viewport.fill_frame = False
            viewport.resolution = record_res
        pose_log = open(os.path.join(args_cli.record, "poses.csv"), "w")
        pose_log.write("frame,sim_time,x,y,yaw\n")

    while sim.is_running():
        data = robot.data
        q = data.joint_pos.torch[0, sdk_to_sim]
        dq = data.joint_vel.torch[0, sdk_to_sim]

        # --- motor commands -> joint torques (same law as the real motor driver and unitree_mujoco) ---
        active = dds.read_command()
        cmd = torch.from_numpy(np.stack([dds.q, dds.dq, dds.kp, dds.kd, dds.tau])).to(device)
        torque = cmd[4] + cmd[2] * (cmd[0] - q) + cmd[3] * (cmd[1] - dq)
        if args_cli.hold_pose:
            torque = 25.0 * (stand_pose - q) - 0.5 * dq
        elif not active:
            torque = -PASSIVE_DAMPING * dq  # no controller: behave like damped, unpowered motors
        torque = motor_torque_limit(torque, dq)
        efforts[0, sdk_to_sim] = torque
        robot.set_joint_effort_target_index(target=efforts)

        scene.write_data_to_sim()
        render = step % args_cli.render_every == 0
        if render and chase is not None:
            chase.update(data.root_pos_w.torch[0], data.root_quat_w.torch[0])
        sim.step(render=render)
        frames += render
        if args_cli.record and render and sim_time >= record_next:
            if record_res and tuple(int(v) for v in viewport.resolution) != record_res:
                viewport.fill_frame = False
                viewport.resolution = record_res
            capture_viewport_to_file(viewport, os.path.join(args_cli.record, f"frame_{record_n:05d}.png"))
            _p, _q = data.root_pos_w.torch[0], data.root_quat_w.torch[0]
            _x, _y, _z, _w = (float(v) for v in _q)
            pose_log.write(f"{record_n},{sim_time:.3f},{float(_p[0]):.3f},{float(_p[1]):.3f},"
                           f"{math.atan2(2.0 * (_w * _z + _x * _y), 1.0 - 2.0 * (_y * _y + _z * _z)):.3f}\n")
            pose_log.flush()
            record_n += 1
            record_next += 1.0 / args_cli.record_fps
        scene.update(dt)
        step += 1
        sim_time += dt

        # --- the parcel on the back: follows the flag file written by go2_nav/delivery.py ---
        if parcel is not None and step % 50 == 0:
            shown = os.path.exists(args_cli.parcel_flag)
            if shown != parcel_shown:
                for part in parcel:
                    (part.MakeVisible if shown else part.MakeInvisible)()
                parcel_shown = shown
                print(f"[go2_twin] PARCEL {'on' if shown else 'off'}", flush=True)

        # --- key R in the controller: put the robot back on its feet (simulator only) ---
        if step % 100 == 0:  # twice a second
            tilt = float(torch.rad2deg(torch.acos(-robot.data.projected_gravity_b.torch[0, 2].clamp(-1, 1))))
            if tilt < UPRIGHT_TILT_DEG:
                upright_poses.append((sim_time, robot.data.root_pos_w.torch[0].clone(), robot.data.root_quat_w.torch[0].clone()))
                del upright_poses[:-40]
        if dds.reset_requested():
            # the newest upright pose that is RESET_BACK_S older than the last upright moment, i.e. before the fall
            pose = root_pose.clone()
            if upright_poses:
                limit = upright_poses[-1][0] - RESET_BACK_S
                _, pos, quat = next((p for p in reversed(upright_poses) if p[0] <= limit), upright_poses[0])
                yaw = math.atan2(2.0 * float(quat[3] * quat[2] + quat[0] * quat[1]), 1.0 - 2.0 * float(quat[1] ** 2 + quat[2] ** 2))
                pose[0, :3] = pos
                pose[0, 2] += 0.05  # a little above the place it stood on; it settles on its folded legs
                pose[0, 3:] = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], device=device)
            robot.write_root_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device))
            robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
            robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
            upright_poses.clear()
            print(f"[go2_twin] RESET to x={float(pose[0, 0]):.2f} y={float(pose[0, 1]):.2f} z={float(pose[0, 2]):.2f}", flush=True)

        # --- robot state -> rt/lowstate ---
        data = robot.data
        quat_xyzw = data.root_quat_w.torch[0]
        vel_w = data.root_lin_vel_w.torch[0]
        # accelerometer = (acceleration - gravity) in the base frame; reads +g on z at rest
        acc_b = quat_apply_inverse(quat_xyzw, (vel_w - prev_vel_w) / dt) - GRAVITY * data.projected_gravity_b.torch[0]
        prev_vel_w = vel_w.clone()
        dds.publish_state(
            q=data.joint_pos.torch[0, sdk_to_sim].cpu().numpy(),
            dq=data.joint_vel.torch[0, sdk_to_sim].cpu().numpy(),
            tau=torque.cpu().numpy(),
            quat_wxyz=quat_xyzw[[3, 0, 1, 2]].cpu().numpy(),  # Isaac Lab 3.0 stores (x, y, z, w)
            gyro=data.root_ang_vel_b.torch[0].cpu().numpy(),
            acc=acc_b.cpu().numpy(),
            pos=data.root_pos_w.torch[0].cpu().numpy(),
            vel=vel_w.cpu().numpy(),
            time_s=sim_time,
        )

        # --- odometry for navigation: the true pose from the simulator, 50 Hz ---
        if step % ODOM_EVERY == 0:
            dds.publish_odom(
                pos=data.root_pos_w.torch[0].cpu().numpy(),
                quat_xyzw=quat_xyzw.cpu().numpy(),
                lin_vel_b=data.root_lin_vel_b.torch[0].cpu().numpy(),
                ang_vel_b=data.root_ang_vel_b.torch[0].cpu().numpy(),
                stamp_s=time.time(),
            )

        # --- lidar: one full revolution every 1 / LIDAR_RATE_HZ seconds ---
        if lidar is not None and sim_time - lidar_stamp >= 1.0 / LIDAR_RATE_HZ - 1e-6:
            lidar_stamp = sim_time
            cloud = lidar_cloud(lidar, data.root_pos_w.torch[0], quat_xyzw, quat_apply, quat_apply_inverse)
            dds.publish_cloud(cloud.cpu().numpy(), stamp_s=time.time())
            if cloud.shape[0] > 0:
                ranges = cloud.norm(dim=1)
                lidar_info = f"  lidar={cloud.shape[0]}pts nearest={float(ranges.min()):.2f}m"
            else:
                lidar_info = "  lidar=0pts"

        # --- keep pace with the wall clock: the controller runs in real time ---
        ahead = wall_start + sim_time - time.perf_counter()
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -0.1:  # fell behind by more than 0.1 s: give up catching up, restart the clock
            wall_start = time.perf_counter() - sim_time
            resyncs += 1

        now = time.perf_counter()
        if now - log_wall >= 2.0:
            rtf = (sim_time - log_sim) / (now - log_wall)
            height = float(data.root_pos_w.torch[0, 2])
            vel_b = data.root_lin_vel_b.torch[0]
            print(
                f"[go2_twin] t={sim_time:7.2f}s  speed={rtf:4.2f}x real time  frames={frames / (now - log_wall):4.1f}/s"
                f"  controller={'on' if active else 'off'}"
                f"  height={height:5.3f}m  vx={float(vel_b[0]):+5.2f}  vy={float(vel_b[1]):+5.2f}"
                f"  yaw_rate={float(data.root_ang_vel_b.torch[0, 2]):+5.2f}"
                f"  tilt={float(torch.rad2deg(torch.acos(-data.projected_gravity_b.torch[0, 2].clamp(-1, 1)))):4.1f}deg"
                f"  resyncs={resyncs}{lidar_info}"
                + (f"  cam_dist={math.dist(chase._eye, [float(v) for v in data.root_pos_w.torch[0]]):.2f}m" if chase and chase._eye and os.environ.get("GO2_CAM_DEBUG") else ""),
                flush=True,
            )
            log_wall, log_sim, frames = now, sim_time, 0

        if args_cli.duration > 0 and sim_time >= args_cli.duration:
            break

    dds.close()


def view(sim: SimulationContext) -> None:
    """Walk-through without the robot: render the scene, the camera is moved by hand."""
    print(f"[go2_twin] VIEW scene={args_cli.scene} light={args_cli.light} (no robot, no DDS)", flush=True)
    frame = 0
    while sim.is_running():
        sim.render()
        frame += 1
        if args_cli.shot and frame == 600:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

            capture_viewport_to_file(get_active_viewport(), args_cli.shot)
        if args_cli.shot and frame == 660:
            print(f"[go2_twin] SHOT {args_cli.shot}", flush=True)
            return


def main():
    sim_cfg = SimulationCfg(dt=PHYSICS_DT, device=args_cli.device, physics=physics_cfg())
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        (x, y), _ = SPAWN[args_cli.scene]
        scene_cfg_cls = {"flat": FlatSceneCfg, "warehouse": WarehouseSceneCfg, "hospital": HospitalSceneCfg, "sdu": SduSceneCfg, "hub": HubSceneCfg, "arena": ArenaSceneCfg, "corridor": CorridorSceneCfg}[args_cli.scene]
        if args_cli.no_robot:
            # only the world and its light: spawn the two assets of the scene config by hand
            cfg = scene_cfg_cls(num_envs=1, env_spacing=2.5)
            world = cfg.terrain if args_cli.scene == "flat" else getattr(cfg, args_cli.scene)
            if args_cli.scene == "flat":
                sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
            else:
                world.spawn.func(world.prim_path, world.spawn)
            if args_cli.scene == "hospital":
                fix_hospital_sky(sim)  # the scene brings its own sky light
                add_hospital_lamps(sim)
            elif hasattr(cfg, "light"):
                cfg.light.spawn.func(cfg.light.prim_path, cfg.light.spawn)
            eye = [float(v) for v in os.environ.get("GO2_EYE", f"{x},{y},1.6").split(",")]
            look = [float(v) for v in os.environ.get("GO2_LOOK", f"{eye[0] + 5.0},{eye[1]},1.5").split(",")]
            sim.set_camera_view(eye, look)  # eye height, looking along the corridor
            sim.reset()
            apply_render_quality()
            view(sim)
            return
        sim.set_camera_view([x + 2.5, y - 2.5, 1.5], [x, y, 0.3])
        scene = instantiate(scene_cfg_cls(num_envs=1, env_spacing=2.5))
        disable_builtin_sensor_prims(sim)
        if args_cli.scene == "hospital":
            fix_hospital_sky(sim)
            add_hospital_lamps(sim)
        sim.reset()
        apply_render_quality()
        run(sim, scene)


if __name__ == "__main__":
    main()
