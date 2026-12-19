"""Fine-tuning on the championship corridor itself (pallets -> krails -> tiles), for the video.

Every robot starts at a random point of the route (assets/arena/corridor.json, "spawns", made by
scenes/route_spawns.py) and is driven along the route by the same waypoint follower as go2_lab/corridor_run.py,
so the policy learns exactly the steps, rails and plates of this corridor. Dias agreed that remembering the
course is fine for the video. Starts from the height-map policy trained on random course-like terrain.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

from unitree_rl_lab.tasks.locomotion.mdp.commands.velocity_command import UniformLevelVelocityCommandCfg

from .velocity_env_cfg import RobotArenaEnvCfg

PROJECT = Path(os.environ.get("GO2_PROJECT", Path(__file__).resolve().parents[8]))
ARENA = PROJECT / "assets" / "arena"
SPAWN_HEIGHT = 0.36  # base above the floor at the start [m]; the robot stands at about 0.32


def _places():
    return json.load(open(ARENA / "corridor.json"))["places"]


def reset_on_route(env, env_ids, yaw_noise: float = 0.3):
    """Put each robot at a random start point of the route, facing the next waypoint (with some noise)."""
    if not hasattr(env, "_route_spawns"):
        env._route_spawns = torch.tensor(_places()["spawns"], device=env.device, dtype=torch.float32)
        env._route_next = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else env_ids
    n = len(ids)
    pick = env._route_spawns[torch.randint(0, len(env._route_spawns), (n,), device=env.device)]
    pos = torch.zeros(n, 3, device=env.device)
    pos[:, 0], pos[:, 1], pos[:, 2] = pick[:, 0], pick[:, 1], pick[:, 2] + SPAWN_HEIGHT
    pos += env.scene.env_origins[ids]
    yaw = torch.deg2rad(pick[:, 3]) + (torch.rand(n, device=env.device) * 2 - 1) * yaw_noise
    quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    default = robot.data.default_root_pose.torch[ids]
    quat = math_utils.quat_mul(default[:, 3:7], quat)
    robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=ids)
    env._route_next[ids] = pick[:, 4].long()


class RouteVelocityCommand(UniformVelocityCommand):
    """Velocity command that follows the corridor route (same law as go2_lab/corridor_run.py)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.route = torch.tensor(_places()["route"], device=self.device, dtype=torch.float32)
        self.wp_i = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # recovery as in Nav2: a robot that has not moved for STUCK_S backs up for BACKUP_S
        self.anchor = torch.zeros(self.num_envs, 2, device=self.device)
        self.still_t = torch.zeros(self.num_envs, device=self.device)
        self.backup_t = torch.zeros(self.num_envs, device=self.device)
        # progress along the route this step [m] (read by the route_progress reward)
        self.prev_d = torch.zeros(self.num_envs, device=self.device)
        self.progress = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        nxt = getattr(self._env, "_route_next", None)
        self.wp_i[env_ids] = nxt[env_ids] if nxt is not None else 0
        self.still_t[env_ids] = 0.0
        self.backup_t[env_ids] = 0.0
        self.prev_d[env_ids] = -1.0  # unknown: no progress counted on the first step
        self.anchor[env_ids] = self.robot.data.root_pos_w.torch[env_ids, :2] - self._env.scene.env_origins[env_ids, :2]
        self.is_standing_env[env_ids] = False
        self.is_heading_env[env_ids] = False

    def _update_command(self):
        c = self.cfg
        pos = self.robot.data.root_pos_w.torch[:, :2] - self._env.scene.env_origins[:, :2]
        yaw = self.robot.data.heading_w.torch
        last = len(self.route) - 1
        d = torch.linalg.norm(self.route[self.wp_i.clamp(max=last)] - pos, dim=1)
        reached = d < c.reach
        self.progress = torch.where(self.prev_d >= 0, self.prev_d - d, torch.zeros_like(d)) + reached.float() * c.reach_bonus
        self.wp_i = torch.where(reached, self.wp_i + 1, self.wp_i)
        self.prev_d = torch.linalg.norm(self.route[self.wp_i.clamp(max=last)] - pos, dim=1)
        self.prev_d[self.wp_i > last] = -1.0
        delta = self.route[self.wp_i.clamp(max=last)] - pos
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        dx, dy = cs * delta[:, 0] + sn * delta[:, 1], -sn * delta[:, 0] + cs * delta[:, 1]
        err = torch.atan2(dy, dx)
        vx = c.v_max * torch.clamp(torch.cos(err), min=0.0) ** 2
        vy = torch.where(err.abs() < 0.6, (c.side_gain * dy).clamp(-c.side_max, c.side_max), torch.zeros_like(dy))
        wz = (c.yaw_gain * err).clamp(-c.yaw_max, c.yaw_max)
        self.vel_command_b[:] = torch.stack([vx, vy, wz], dim=1)
        dt = self._env.step_dt
        moved = torch.linalg.norm(pos - self.anchor, dim=1) > c.stuck_dist
        self.anchor = torch.where(moved.unsqueeze(1), pos, self.anchor)
        self.still_t = torch.where(moved, torch.zeros_like(self.still_t), self.still_t + dt)
        start = (self.still_t > c.stuck_s) & (self.backup_t <= 0) & (self.wp_i <= last)
        self.backup_t = torch.where(start, torch.full_like(self.backup_t, c.backup_s), self.backup_t - dt)
        self.still_t[start] = 0.0
        backing = self.backup_t > 0
        self.vel_command_b[backing] = torch.tensor([-0.3, 0.0, 0.0], device=self.device)
        self.vel_command_b[self.wp_i > last] = 0.0


def route_progress(env, command_name: str = "base_velocity"):
    """Metres gained towards the next waypoint this step (plus a bonus per waypoint), per second."""
    term = env.command_manager.get_term(command_name)
    return (term.progress / env.step_dt).clamp(-1.0, 3.0)


@configclass
class RouteVelocityCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = RouteVelocityCommand
    v_max: float = 0.6
    reach: float = 0.20
    reach_bonus: float = 0.5  # m-equivalent of progress for reaching a waypoint
    yaw_gain: float = 1.8
    yaw_max: float = 1.0
    side_gain: float = 0.8
    side_max: float = 0.3
    stuck_dist: float = 0.08  # m
    stuck_s: float = 2.0
    backup_s: float = 1.0


@configclass
class RobotCorridorTrainEnvCfg(RobotArenaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.env_spacing = 0.0  # every robot on the same corridor, each in its own physics world
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=str(ARENA / "corridor.usdc"),
            env_spacing=0.0,
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
        )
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
        old = self.commands.base_velocity
        self.commands.base_velocity = RouteVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(1e6, 1e6),
            rel_standing_envs=0.0,
            debug_vis=False,
            ranges=old.limit_ranges,
            limit_ranges=old.limit_ranges,
        )
        self.events.reset_base = EventTerm(func=reset_on_route, mode="reset")
        # velocity tracking alone pays well for standing still when the command is a pure turn that the
        # robot cannot do (stuck at the K-rails entry); reward getting along the route itself
        self.rewards.route_progress = RewTerm(func=route_progress, weight=1.0)
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.episode_length_s = 20.0


@configclass
class RobotCorridorTrainPlayEnvCfg(RobotCorridorTrainEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32


@configclass
class RobotCorridorTrainBlindEnvCfg(RobotCorridorTrainEnvCfg):
    """The same fine-tuning on the corridor for the blind baseline: no height map in the observations."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.scene.height_scanner = None
