"""Measure which step heights a trained Go2 policy clears. No window, about two minutes per speed.

Run from the IsaacLab folder:

    GO2_EVAL_SPEED=0.5 LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run --no-sync python \
        ../go2_lab/eval_steps.py --task Unitree-Go2-Step-Eval --checkpoint latest physics=newton_mjwarp

One row of test tiles: flat ground, then for each height a staircase to climb ("up") and one to
descend ("down"), five steps each. Every robot gets one attempt: walk straight at the commanded speed
for 20 s. "cleared" = left the staircase on its feet, "fell" = body hit the ground or it tipped over,
"stuck" = still on the stairs when the time ran out.

Side effect: writes exported/policy.onnx next to the checkpoint (what go2_ctrl loads).
"""

import os

import _env  # noqa: F401  (sets sys.path and model paths)

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.terrains as terrain_gen  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

import unitree_rl_lab.tasks  # noqa: F401, E402  (registers the Unitree-Go2-* tasks)
from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402
from isaaclab_rl.entrypoints.backends import play_rsl_rl  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2.velocity_env_cfg import RobotRoughEnvCfg  # noqa: E402

SPEED = float(os.environ.get("GO2_EVAL_SPEED", "0.5"))
HEIGHTS_CM = [4, 6, 8, 10, 12]
ROBOTS_PER_TILE = int(os.environ.get("GO2_EVAL_ROBOTS", "40"))
# Video mode: GO2_EVAL_TILES=up_12cm picks the tiles to build (comma-separated), robots then all face +x
# and the camera looks at the first tile. Add --video --video_length 450 --viz newton_gl to the command.
ONLY_TILES = [t for t in os.environ.get("GO2_EVAL_TILES", "").split(",") if t]
CLEAR_DISTANCE = 3.3  # m from the tile centre; the steps end at 3.0 m


def _tiles():
    tiles = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
    for cm in HEIGHTS_CM:
        common = dict(
            proportion=1.0,
            step_height_range=(cm / 100, cm / 100),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        )
        # inverted pyramid: the robot starts in the pit and climbs out
        tiles[f"up_{cm}cm"] = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(**common)
        # pyramid: the robot starts on top and walks down
        tiles[f"down_{cm}cm"] = terrain_gen.MeshPyramidStairsTerrainCfg(**common)
    return tiles


@configclass
class RobotStepEvalCfg(RobotRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        tiles = _tiles()
        if ONLY_TILES:
            tiles = {name: tiles[name] for name in ONLY_TILES}
            self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-1.2, 1.2), "yaw": (0.0, 0.0)}
            from isaaclab.visualizers import VisualizerCfg

            self.sim.default_visualizer_cfg = VisualizerCfg(eye=(4.6, -3.2, 1.4), lookat=(1.4, 0.0, -0.35), focal_length=18.0)
        self.scene.num_envs = ROBOTS_PER_TILE * len(tiles)
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator = terrain_gen.TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=1,
            num_cols=len(tiles),
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=True,  # gives one column per tile type, in the order above
            sub_terrains=tiles,
        )
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.events.push_robot = None
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = 0.0
        for ranges in (cmd.ranges, cmd.limit_ranges):
            ranges.lin_vel_x = (SPEED, SPEED)
            ranges.lin_vel_y = (0.0, 0.0)
            ranges.ang_vel_z = (0.0, 0.0)

    def play_mode(self):
        pass  # keep the evaluation layout; the base class would shrink it to 32 robots


gym.register(
    id="Unitree-Go2-Step-Eval",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:RobotStepEvalCfg",
        "play_env_cfg_entry_point": f"{__name__}:RobotStepEvalCfg",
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


def _evaluate(step, *, dt, args_cli, env_cfg):
    env = _captured["env"]
    robot = env.scene["robot"]
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
    tile = _t(env.scene.terrain.terrain_types).long()
    origins = env.scene.env_origins
    n = env.num_envs
    RUNNING, CLEARED, FELL = 0, 1, 2
    state = torch.zeros(n, dtype=torch.long, device=env.device)
    clear_time = torch.zeros(n, device=env.device)
    speed_sum = torch.zeros(n, device=env.device)
    speed_n = torch.zeros(n, device=env.device)
    steps = int(env.max_episode_length) - 2  # stop just before the time-out reset
    for i in range(steps):
        with torch.inference_mode():
            step()
        fell_now = env.termination_manager.terminated.clone()
        rel = (_t(robot.data.root_pos_w)[:, :2] - origins[:, :2]).abs().max(dim=1).values
        running = state == RUNNING
        state[running & fell_now] = FELL
        cleared_now = running & ~fell_now & (rel >= CLEAR_DISTANCE)
        state[cleared_now] = CLEARED
        clear_time[cleared_now] = (i + 1) * dt
        if i * dt >= 2.0:  # skip the start-up
            on_course = state == RUNNING
            speed_sum[on_course] += _t(robot.data.root_lin_vel_b)[on_course, 0]
            speed_n[on_course] += 1
    print(f"EVAL speed command {SPEED:.2f} m/s, {ROBOTS_PER_TILE} robots per tile, one 20 s attempt each")
    print("EVAL tile        cleared  fell  stuck  time_to_clear_s  mean_speed_m_s")
    for j, name in enumerate(names):
        m = tile == j
        total = int(m.sum())
        cleared = int((state[m] == CLEARED).sum())
        fell = int((state[m] == FELL).sum())
        t = clear_time[m][state[m] == CLEARED]
        t_txt = f"{t.mean():.1f}" if len(t) else "-"
        v = speed_sum[m].sum() / speed_n[m].sum().clamp(min=1)
        print(f"EVAL {name:11s} {cleared:3d}/{total:<3d}  {fell:4d}  {total - cleared - fell:5d}  {t_txt:>15s}  {v:14.2f}")


play_rsl_rl.create_rsl_rl_runner = _capture_env
play_rsl_rl.run_playback = _evaluate

if __name__ == "__main__":
    raise SystemExit(run_play_cli())
