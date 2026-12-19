"""A fleet of Go2 robots delivering in the hub building at once: the opening shot of the delivery reel.

Every robot runs the flat walking policy (Unitree-Go2-Velocity-Flat, 2026-11-29) and gets its velocity command from
a small planner here: A* on the global costmap that Nav2 built from the lidar map (go2_nav, the run of 2026-12-11),
pure pursuit along the path, and traffic rules so that robots do not run into each other:
  - one robot at a time through a door (a lock per door; the others wait about 2 m before it);
  - a robot slows down behind another and stops at 0.8 m; oncoming robots both step to their right;
  - a robot blocked by one that stands still steps around it; a robot stuck for 2.5 s steps aside.
The robots are in separate physics worlds (as in training), so the rules are what keeps them apart.
Tasks: shop -> random room (101, 102, 103, 201, lounge) -> shop ..., a short stop at each end.
Camera: straight down over the building, coming down from GO2_CAM_H0 to GO2_CAM_H1 metres (X down, Y right).
  GO2_FLEET (robots, default 24), GO2_FLEET_SEED, GO2_FLEET_GRID (costmap npz, map frame), GO2_V (max speed).
Run from the IsaacLab folder:
    uv run --no-sync python ../go2_lab/fleet.py --task Unitree-Go2-Fleet --checkpoint <flat model.pt> --video \
        --video_length <steps, 50 a second> physics=physx
"""
import heapq
import math
import os

import numpy as np

import _env  # noqa: F401

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402

import unitree_rl_lab.tasks  # noqa: F401, E402
from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp.commands.velocity_command import UniformLevelVelocityCommandCfg  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2 import velocity_env_cfg as vc  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUB_USD = os.path.join(PROJECT, "assets", "hub", os.environ.get("GO2_HUB_USD", "hub_visual.usda"))  # hub.usdc minus 12 empty meshes (Newton)
GRID = os.environ.get("GO2_FLEET_GRID", "/tmp/g2r/A/slam/grids.npz")
N = int(os.environ.get("GO2_FLEET", "24"))
SEED = int(os.environ.get("GO2_FLEET_SEED", "3"))
V_MAX = float(os.environ.get("GO2_V", "1.0"))
CAM = dict(h0=float(os.environ.get("GO2_CAM_H0", "31")), h1=float(os.environ.get("GO2_CAM_H1", "21")),
           t0=float(os.environ.get("GO2_CAM_T0", "3")), t1=float(os.environ.get("GO2_CAM_T1", "27")))
HOME = (1.8, 11.0)  # the map frame of the lidar map starts here (yaw 0)
REGIONS = {"shop": (0.8, 11.2, 16.8, 23.2), "lounge": (12.8, 19.2, 16.8, 23.2), "r201": (20.8, 31.2, 16.8, 23.2),
           "r101": (0.8, 10.0, 0.8, 5.2), "r102": (11.4, 20.6, 0.8, 5.2), "r103": (22.0, 31.2, 0.8, 5.2),
           "hall": (2.0, 30.0, 7.2, 14.8)}
ROOMS = ["r101", "r102", "r103", "r201", "lounge"]
DOORS = np.array([(0.95, 6.0), (11.617, 6.0), (22.283, 6.0), (10.0, 16.0), (20.95, 16.0)])
DOOR_R, DOOR_WAIT, LOOK_DOOR = 1.3, 2.4, 3.2
WAIT_LOAD, WAIT_DROP = 1.6, 1.0
WAIT_FAIR = 3.0


class Planner:
    def __init__(self):
        d = np.load(GRID)
        cost, (ox, oy, res) = d["cost"].astype(np.int16), d["cost_info"]
        self.cost, self.res = np.where(cost < 0, 100, cost), float(res)
        self.ox, self.oy = float(ox) + HOME[0], float(oy) + HOME[1]
        self.rng = np.random.default_rng(SEED)
        # cells reachable from the hall (the lidar map has a few closed pockets, e.g. between shop shelves)
        from collections import deque

        self.reach = np.zeros(self.cost.shape, bool)
        s0 = self.nearest_free(*self.cell(8.0, 11.0))
        self.reach[s0] = True
        q = deque([s0])
        while q:
            r, c = q.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    n = (r + dr, c + dc)
                    if self.ok(*n) and not self.reach[n]:
                        self.reach[n] = True
                        q.append(n)

    def cell(self, x, y):
        return int((y - self.oy) / self.res), int((x - self.ox) / self.res)

    def xy(self, r, c):
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res

    def ok(self, r, c, lim=99):
        return 0 <= r < self.cost.shape[0] and 0 <= c < self.cost.shape[1] and self.cost[r, c] < lim

    def nearest_free(self, r, c):
        for rad in range(0, 12):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if self.ok(r + dr, c + dc, 60):
                        return r + dr, c + dc
        return r, c

    def astar(self, a, b):
        s, g = self.nearest_free(*self.cell(*a)), self.nearest_free(*self.cell(*b))
        openq, came, gs = [(0.0, s)], {s: None}, {s: 0.0}
        steps = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                break
            for dr, dc, ln in steps:
                n = (cur[0] + dr, cur[1] + dc)
                if not self.ok(*n):
                    continue
                ng = gs[cur] + ln * (1.0 + self.cost[n] / 25.0)
                if ng < gs.get(n, 1e18):
                    gs[n], came[n] = ng, cur
                    heapq.heappush(openq, (ng + 1.3 * math.hypot(n[0] - g[0], n[1] - g[1]), n))
        if g not in came:
            return None
        cells, cur = [], g
        while cur is not None:
            cells.append(cur); cur = came[cur]
        cells.reverse()
        # shortcut along straight lines over cheap cells, then back to metres
        keep, i = [cells[0]], 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self.clear(cells[i], cells[j]):
                j -= 1
            keep.append(cells[j]); i = j
        pts = [self.xy(*c) for c in keep]
        dense = []
        for p, q in zip(pts, pts[1:]):
            n = max(1, int(math.dist(p, q) / 0.2))
            dense += [(p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n) for k in range(n)]
        dense.append(pts[-1])
        return np.array(dense)

    def clear(self, a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        for k in range(n + 1):
            r = round(a[0] + (b[0] - a[0]) * k / n); c = round(a[1] + (b[1] - a[1]) * k / n)
            if not self.ok(r, c, 45):
                return False
        return True

    def sample(self, region, avoid, min_d=1.5):
        x0, x1, y0, y1 = REGIONS[region]
        lim, md = (30, 1.1) if region == "shop" else (1, min_d)
        for tries in range(800):
            x, y = self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)
            r, c = self.cell(x, y)
            if self.ok(r, c, lim) and self.reach[r, c] and all(math.dist((x, y), q) > (md if tries < 600 else 0.8) for q in avoid):
                return (x, y)
        r, c = self.nearest_free(*self.cell((x0 + x1) / 2, (y0 + y1) / 2))
        return self.xy(r, c)


_PLAN = None


def planner():
    global _PLAN
    if _PLAN is None:
        _PLAN = Planner()
    return _PLAN


def initial_layout():
    """Start places and first tasks: some robots loading in the shop, some dropping in the rooms, some in the hall."""
    p = planner()
    starts, tasks = [], []
    plan = (["shop"] * 3 + [r for r in ROOMS for _ in range(3)] + ["hall"] * 6)[:N]
    plan += ["hall"] * (N - len(plan))
    for reg in plan:
        xy = p.sample(reg, starts, 1.6)
        starts.append(xy)
        if reg == "shop":
            tasks.append(("load", p.rng.uniform(0.0, WAIT_LOAD)))
        elif reg == "hall":
            tasks.append(("go_shop" if p.rng.random() < 0.5 else "go_room", 0.0))
        else:
            tasks.append(("drop", p.rng.uniform(0.0, WAIT_DROP)))
    yaws = p.rng.uniform(-math.pi, math.pi, len(starts))
    return np.array(starts), yaws, tasks


def Usd_iter(prim):
    from pxr import Usd

    return Usd.PrimRange(prim)


def reset_fleet(env, env_ids):
    if not hasattr(env, "_fleet_start"):
        env._fleet_start = initial_layout()
        if os.environ.get("GO2_FLEET_PLANE") != "1":
            from pxr import UsdGeom

            import isaaclab.sim.utils as su

            stage = su.get_current_stage()
            from pxr import Gf, Vt

            for i in range(env.num_envs):  # looks only: the lidar and the order box on the back of every robot
                base = f"/World/envs/env_{i}/Robot/base"
                if not stage.GetPrimAtPath(base).IsValid():
                    continue
                cyl = UsdGeom.Cylinder.Define(stage, base + "/fleet_lidar")
                cyl.CreateRadiusAttr(0.05); cyl.CreateHeightAttr(0.075)
                cyl.AddTranslateOp().Set(Gf.Vec3d(0.145, 0.0, 0.12))
                cyl.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.15, 0.22, 0.35)]))
                box = UsdGeom.Cube.Define(stage, base + "/fleet_box")
                box.CreateSizeAttr(1.0)
                box.AddTranslateOp().Set(Gf.Vec3d(-0.06, 0.0, 0.105)); box.AddScaleOp().Set(Gf.Vec3f(0.28, 0.20, 0.05))
                box.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.95, 0.45, 0.08)]))
            for path in ("/World/ground",):
                prim = stage.GetPrimAtPath(path)
                if prim.IsValid():
                    for child in Usd_iter(prim):
                        if child.IsA(UsdGeom.Gprim):
                            UsdGeom.Imageable(child).MakeInvisible()
    starts, yaws, _ = env._fleet_start
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else env_ids
    n = len(ids)
    default = robot.data.default_root_pose.torch[ids]
    pos = default[:, :3].clone()
    st = torch.tensor(starts, device=env.device, dtype=torch.float32)[ids]
    pos[:, 0], pos[:, 1] = st[:, 0], st[:, 1]
    yaw = torch.tensor(yaws, device=env.device, dtype=torch.float32)[ids]
    quat = math_utils.quat_mul(default[:, 3:7], math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw))
    robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=ids)


class FleetCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.p = planner()
        self.state = None

    def _resample_command(self, env_ids):
        self.is_standing_env[env_ids] = False
        self.is_heading_env[env_ids] = False

    def _new_leg(self, i, pos, kind):
        s = self.state
        others = [tuple(s["goal"][j]) for j in range(N) if j != i and s["goal"][j] is not None] + \
                 [tuple(pos[j]) for j in range(N) if j != i]
        if kind == "go_shop":
            goal = self.p.sample("shop", others)
        else:
            room = ROOMS[int(self.p.rng.integers(len(ROOMS)))]
            goal = self.p.sample(room, others)
        path = self.p.astar(tuple(pos[i]), goal)
        if path is None:
            s["phase"][i], s["timer"][i] = ("load" if kind == "go_shop" else "drop"), 1.0
            return
        s["phase"][i], s["goal"][i], s["path"][i], s["k"][i] = kind, goal, path, 0

    def _update_command(self):
        env = self._env
        dt = env.step_dt
        t = env.common_step_counter * dt
        pos = (self.robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]).cpu().numpy()
        yaw = self.robot.data.heading_w.torch.cpu().numpy()
        if self.state is None:
            _, _, tasks = env._fleet_start if hasattr(env, "_fleet_start") else initial_layout()
            self.state = dict(phase=[k for k, _ in tasks], timer=[w for _, w in tasks], goal=[None] * N, path=[None] * N,
                              k=[0] * N, users=[set() for _ in DOORS], dir=[0] * len(DOORS),
                              wait_t=[{} for _ in DOORS], wait_dir=[{} for _ in DOORS], still=np.zeros(N), anchor=pos.copy(), dodge=np.zeros(N),
                              speed=np.zeros(N))
        s = self.state
        cmd = np.zeros((N, 3), np.float32)
        moving = np.array([ph.startswith("go") for ph in s["phase"]])
        # tasks: wait, then the next leg
        for i in range(N):
            ph = s["phase"][i]
            if ph in ("load", "drop"):
                s["timer"][i] -= dt
                if s["timer"][i] <= 0 and t > 1.5:
                    self._new_leg(i, pos, "go_room" if ph == "load" else "go_shop")
            elif ph in ("go_shop", "go_room") and s["path"][i] is None:
                self._new_leg(i, pos, ph)
        moving = np.array([ph.startswith("go") for ph in s["phase"]])
        # door locks
        need = [set() for _ in range(N)]
        for i in range(N):
            if not moving[i]:
                continue
            path, k = s["path"][i], s["k"][i]
            ahead, acc = [pos[i]], 0.0
            for q in path[k:]:
                acc += math.dist(ahead[-1], q); ahead.append(q)
                if acc > LOOK_DOOR:
                    break
            ahead = np.array(ahead)
            dd = np.linalg.norm(ahead[:, None, :] - DOORS[None, :, :], axis=2).min(axis=0)
            need[i] = set(np.nonzero(dd < DOOR_R)[0].tolist())
        # doors: robots going the same way pass one after another; the other way waits until the doorway is clear,
        # and once somebody has waited WAIT_FAIR s no new robot of the passing flow is let in
        for d in range(len(DOORS)):
            s["users"][d] = {u for u in s["users"][d] if d in need[u] or np.linalg.norm(pos[u] - DOORS[d]) <= DOOR_R + 0.2}
            if not s["users"][d]:
                s["dir"][d] = 0
        held = np.zeros(N, bool)
        waiting_now = [set() for _ in DOORS]
        for i in range(N):
            for d in sorted(need[i]):
                if i in s["users"][d]:
                    continue
                goal_y = s["path"][i][-1][1]
                di = 1 if goal_y > DOORS[d][1] else -1
                fair_block = any(s["wait_t"][d].get(j, 0.0) > WAIT_FAIR for j in s["wait_t"][d] if s["wait_dir"][d].get(j) != di)
                if (not s["users"][d] or (s["dir"][d] == di and not fair_block)):
                    s["users"][d].add(i); s["dir"][d] = di
                elif np.linalg.norm(pos[i] - DOORS[d]) > DOOR_R:
                    if np.linalg.norm(pos[i] - DOORS[d]) < DOOR_WAIT + 0.6:
                        held[i] = True
                        waiting_now[d].add(i)
                        s["wait_t"][d][i] = s["wait_t"][d].get(i, 0.0) + dt
                        s["wait_dir"][d][i] = di
        for d in range(len(DOORS)):
            for j in list(s["wait_t"][d]):
                if j not in waiting_now[d]:
                    s["wait_t"][d].pop(j, None); s["wait_dir"][d].pop(j, None)
        # follow the path
        for i in range(N):
            if not moving[i]:
                continue
            path = s["path"][i]
            k = s["k"][i]
            seg = path[k:min(len(path), k + 12)]
            k += int(np.argmin(np.linalg.norm(seg - pos[i], axis=1)))
            s["k"][i] = k
            if np.linalg.norm(path[-1] - pos[i]) < 0.3:
                s["phase"][i] = "load" if s["phase"][i] == "go_shop" else "drop"
                s["timer"][i] = WAIT_LOAD if s["phase"][i] == "load" else WAIT_DROP
                s["path"][i], s["goal"][i] = None, None
                continue
            look = path[min(len(path) - 1, k + 3)]
            dx, dy = look - pos[i]
            c, sn = math.cos(yaw[i]), math.sin(yaw[i])
            bx, by = c * dx + sn * dy, -sn * dx + c * dy
            err = math.atan2(by, bx)
            near_end = np.linalg.norm(path[-1] - pos[i])
            vmax = V_MAX * min(1.0, 0.35 + near_end / 1.5)
            cmd[i] = (vmax * max(0.0, math.cos(err)) ** 2, 0.0, max(-1.0, min(1.0, 1.8 * err)))
            if held[i]:
                cmd[i, 0] = 0.0
        # traffic between robots
        for i in range(N):
            if not moving[i] or held[i]:
                continue
            c, sn = math.cos(yaw[i]), math.sin(yaw[i])
            scale, side = 1.0, 0.0
            for j in range(N):
                if j == i:
                    continue
                dx, dy = pos[j] - pos[i]
                d = math.hypot(dx, dy)
                if d > 1.9:
                    continue
                bx, by = c * dx + sn * dy, -sn * dx + c * dy
                a = math.atan2(by, bx)
                if abs(a) > 1.25:
                    continue
                scale = min(scale, max(0.0, (d - 0.8) / 0.8))
                standing = s["speed"][j] < 0.05
                opposite = math.cos(yaw[i] - yaw[j]) < -0.3
                if standing and d < 1.5:
                    side += -0.32 if by > 0 else 0.32  # step around it, away from its side
                    scale = max(scale, 0.25)
                elif opposite:
                    side += -0.3  # oncoming: keep right
                    scale = max(scale, 0.3)
                elif d < 1.2 and j < i and abs(a) < 0.9:
                    scale = min(scale, 0.15)
            cmd[i, 0] *= scale
            cmd[i, 1] = max(-0.35, min(0.35, side))
        # stuck: step aside for a moment
        moved = np.linalg.norm(pos - s["anchor"], axis=1) > 0.1
        s["anchor"][moved] = pos[moved]
        s["still"] = np.where(moved | ~moving, 0.0, s["still"] + dt)
        start = (s["still"] > 2.5) & (s["dodge"] <= 0)
        s["dodge"] = np.where(start, 1.2, s["dodge"] - dt)
        s["still"][start] = 0.0
        for i in np.nonzero((s["dodge"] > 0) & moving)[0]:
            cmd[i] = (0.15, 0.35 if i % 2 else -0.35, 0.0)
        s["speed"] = np.linalg.norm(self.robot.data.root_lin_vel_b.torch[:, :2].cpu().numpy(), axis=1)
        if os.environ.get("GO2_FLEET_TEST") == "1":  # diagnostics: everybody straight ahead
            cmd[:] = (0.6, 0.0, 0.0)
            if env.common_step_counter % 25 == 0:
                z = self.robot.data.root_pos_w.torch[:, 2].cpu().numpy()
                print(f"[fleet-test] t={t:.1f} v={s['speed'].mean():.2f} vmin={s['speed'].min():.2f} z={z.mean():.2f} zmin={z.min():.2f}", flush=True)
        self.vel_command_b[:] = torch.tensor(cmd, device=self.device)
        # camera: straight down over the building, coming down slowly
        u = min(1.0, max(0.0, (t - CAM["t0"]) / (CAM["t1"] - CAM["t0"])))
        u = u * u * (3 - 2 * u)
        h = CAM["h0"] + (CAM["h1"] - CAM["h0"]) * u
        if env.common_step_counter % 50 == 0:
            print(f"[fleet] t={t:.1f} h={h:.1f} moving={int(moving.sum())} held={int(held.sum())} "
                  f"v_mean={float(s['speed'].mean()):.2f} cmd_mean={float(np.abs(cmd[:, 0]).mean()):.2f} "
                  f"phases={sorted(set(s['phase']))} p0=({pos[0, 0]:.1f},{pos[0, 1]:.1f})", flush=True)
        try:
            eye, target = (16.0 + 0.01, 12.0, h), (16.0, 12.0, 0.0)
            env.sim.set_camera_view(eye, target)
            for viz in getattr(env.sim, "_visualizers", []):  # headless: the frames come from this camera prim
                cp = getattr(viz, "_controlled_camera_path", None)
                if cp and hasattr(viz, "_set_usd_camera_pose"):
                    viz._set_usd_camera_pose(cp, eye, target)
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_cam_warned", False):
                print("[fleet] camera:", e); self._cam_warned = True


@configclass
class FleetCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = FleetCommand


@configclass
class FleetCfg(vc.RobotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = N
        self.scene.env_spacing = 0.0
        # physics floor: the flat plane of training (terrain, collides with every robot); the building on top of it
        # as a separate asset (its walls and furniture are only for the picture: the planner keeps robots off them)
        if os.environ.get("GO2_FLEET_PLANE") != "1":
            self.scene.hub = AssetBaseCfg(prim_path="/World/Hub", spawn=sim_utils.UsdFileCfg(usd_path=HUB_USD))
            self.scene.sky_light = None  # the building brings its own sky and sun
        if os.environ.get("GO2_ARMATURE"):
            self.scene.robot.actuators["GO2HV"].armature = float(os.environ["GO2_ARMATURE"])
        # looks only (added to the stage after the physics is built, see add_looks): lidar and box on the back
        if False:
            self.scene.fleet_lidar = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base/fleet_lidar",
            spawn=sim_utils.CylinderCfg(radius=0.05, height=0.075, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.2, 0.32))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.145, 0.0, 0.12)))
            self.scene.fleet_box = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Robot/base/fleet_box",
                spawn=sim_utils.CuboidCfg(size=(0.28, 0.20, 0.05), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.45, 0.08))),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.06, 0.0, 0.105)))
        old = self.commands.base_velocity
        self.commands.base_velocity = FleetCommandCfg(asset_name="robot", resampling_time_range=(1e6, 1e6), rel_standing_envs=0.0,
                                                      debug_vis=False, ranges=old.limit_ranges, limit_ranges=old.limit_ranges)
        self.events.reset_base = EventTerm(func=reset_fleet, mode="reset")
        self.events.push_robot = None
        self.terminations.time_out = None
        self.terminations.base_contact = None
        self.terminations.bad_orientation = None
        self.curriculum.lin_vel_cmd_levels = None
        self.episode_length_s = 1e5
        from isaaclab_visualizers.kit import KitVisualizerCfg

        w, h = (int(v) for v in os.environ.get("GO2_CAM_SIZE", "1080x1920").split("x"))
        self.sim.visualizer_cfgs = [KitVisualizerCfg(headless=True, window_width=w, window_height=h, origin_type="world",
                                                     eye=(16.01, 12.0, CAM["h0"]), lookat=(16.0, 12.0, 0.0))]

    def play_mode(self):
        pass


gym.register(
    id="Unitree-Go2-Fleet",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:FleetCfg",
        "play_env_cfg_entry_point": f"{__name__}:FleetCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:Go2PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

if __name__ == "__main__":
    raise SystemExit(run_play_cli())
