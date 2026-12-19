"""Many Go2 robots on the championship corridor at once, the way the fine-tuning ran: the training shot of the reel.

The task is Unitree-Go2-Corridor-Train as it was trained (corridor_train_cfg.py): every robot starts at a random
point of the route, the route follower gives the commands, a robot that falls is put back on the route, each robot
is in its own physics world. Only what the picture needs is changed:
  - the number of robots (GO2_CROWD, default 1024; training used 4096);
  - in training all robots walked on ONE corridor and passed through each other, which on a picture is a white
    heap. Here (GO2_GRID=1, default) the scene is assets/arena/corridor_grid.usdc, the same corridor repeated
    side by side (scenes/corridor_grid.py), and the robots are dealt over the copies, GO2_CROWD / copies on each.
    GO2_GRID=0: one corridor as in training;
  - a small random shift of every start (GO2_JITTER [m]), so that robots of one start point do not hide each other;
  - the actions are sampled from the policy's distribution, as PPO does while it trains (GO2_SAMPLE=1, default);
    the play command alone would run the mean action, and with it the untrained policy of iteration 0 just stands;
  - no pushes; a fixed Kit (RTX) camera: GO2_CAM_EYE, GO2_CAM_LOOK (scene coordinates [m]). Its lens cannot be set:
    the Kit visualizer takes no focal length, and writing focalLength on /OmniverseKit_Persp did not change the
    picture (2026-12-09); the view is 60 degrees across the frame. For a closer view render larger
    (GO2_CAM_SIZE=2160x3840) and show a part of the frame, as video/build_reel_v4.py does.

Run from the IsaacLab folder (video/render_crowd.sh does it):

    GO2_CROWD=1024 GO2_CAM_SIZE=1080x1920 LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run --no-sync \\
        python ../go2_lab/corridor_crowd.py --task Unitree-Go2-Corridor-Crowd --checkpoint <model.pt> \\
        --video --video_length <steps, 50 a second>

The clip lands in videos/play next to the checkpoint.
"""

import json
import os

import _env  # noqa: F401  (sets sys.path and model paths)

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402

import unitree_rl_lab.tasks  # noqa: F401, E402  (registers the Unitree-Go2-* tasks)
from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2 import corridor_train_cfg as ct  # noqa: E402

JITTER = float(os.environ.get("GO2_JITTER", "0.12"))
GRID = os.environ.get("GO2_GRID", "1") == "1"
SAMPLE = os.environ.get("GO2_SAMPLE", "1") == "1"


def reset_spread(env, env_ids):
    """corridor_train_cfg.reset_on_route with every start moved a little sideways and along (GO2_JITTER), and,
    with the grid of corridors, every robot given its copy of the corridor (the env origins) before the first start."""
    if not hasattr(env, "_route_spawns"):
        env._route_spawns = torch.tensor(ct._places()["spawns"], device=env.device, dtype=torch.float32)
        env._route_next = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        if GRID:
            copies = torch.tensor(json.load(open(ct.ARENA / "corridor_grid.json"))["origins"], device=env.device)
            env.scene.terrain.env_origins[:] = copies[torch.arange(env.num_envs, device=env.device) % len(copies)]
            print(f"[crowd] {env.num_envs} robots on {len(copies)} corridors")
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else env_ids
    n = len(ids)
    pick = env._route_spawns[torch.randint(0, len(env._route_spawns), (n,), device=env.device)]
    pos = torch.zeros(n, 3, device=env.device)
    pos[:, 0], pos[:, 1], pos[:, 2] = pick[:, 0], pick[:, 1], pick[:, 2] + ct.SPAWN_HEIGHT
    pos[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * JITTER
    pos += env.scene.env_origins[ids]
    yaw = torch.deg2rad(pick[:, 3]) + (torch.rand(n, device=env.device) * 2 - 1) * 0.3
    quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    quat = math_utils.quat_mul(robot.data.default_root_pose.torch[ids][:, 3:7], quat)
    robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=ids)
    env._route_next[ids] = pick[:, 4].long()


@configclass
class CrowdCfg(ct.RobotCorridorTrainEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = int(os.environ.get("GO2_CROWD", "1024"))
        self.events.push_robot = None
        self.events.reset_base = EventTerm(func=reset_spread, mode="reset")
        if GRID:
            self.scene.terrain.usd_path = str(ct.ARENA / "corridor_grid.usdc")
        from isaaclab_visualizers.kit import KitVisualizerCfg

        eye, look = ("0,-10,20", "0,30,0") if GRID else ("0,-2.0,3.6", "0,4.77,0")
        eye = tuple(float(v) for v in os.environ.get("GO2_CAM_EYE", eye).split(","))
        look = tuple(float(v) for v in os.environ.get("GO2_CAM_LOOK", look).split(","))
        width, height = (int(v) for v in os.environ.get("GO2_CAM_SIZE", "1080x1920").split("x"))
        self.sim.visualizer_cfgs = [KitVisualizerCfg(
            headless=True, window_width=width, window_height=height, origin_type="world", eye=eye, lookat=look)]

    def play_mode(self):
        pass  # keep this layout


gym.register(
    id="Unitree-Go2-Corridor-Crowd",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:CrowdCfg",
        "play_env_cfg_entry_point": f"{__name__}:CrowdCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:Go2PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

def sample_actions():
    """Make the play command act as the training rollouts did: actions sampled, not the mean."""
    from rsl_rl.runners import OnPolicyRunner

    get_policy = OnPolicyRunner.get_inference_policy

    class Sampling:
        def __init__(self, model):
            self.model = model

        def __call__(self, obs):
            return self.model(obs, stochastic_output=True)

        def reset(self, dones=None):
            self.model.reset(dones)

    OnPolicyRunner.get_inference_policy = lambda self, device=None: Sampling(get_policy(self, device))


if __name__ == "__main__":
    if SAMPLE:
        sample_actions()
    raise SystemExit(run_play_cli())
