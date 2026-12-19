"""Many Go2 robots on flat ground with the flat velocity task as it was trained (Unitree-Go2-Velocity-Flat,
2026-11-29): the "learning to walk" shot of the delivery reel. Like go2_lab/corridor_crowd.py: actions sampled from
the policy's distribution (as PPO does while it trains), no pushes, a fixed Kit camera.
  GO2_CROWD (default 1024), GO2_SPACING [m] (default 2.0), GO2_CAM_EYE / GO2_CAM_LOOK / GO2_CAM_SIZE.
Run from the IsaacLab folder (video/render_flat_crowd.sh does it):
    uv run --no-sync python ../go2_lab/flat_crowd.py --task Unitree-Go2-Flat-Crowd --checkpoint <model.pt> --video --video_length <steps>
"""
import os

import _env  # noqa: F401

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402

from isaaclab.utils import configclass  # noqa: E402

import unitree_rl_lab.tasks  # noqa: F401, E402
from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2 import velocity_env_cfg as vc  # noqa: E402

import corridor_crowd  # noqa: E402  (sample_actions; also registers its own task, harmless)


@configclass
class FlatCrowdCfg(vc.RobotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = int(os.environ.get("GO2_CROWD", "1024"))
        self.scene.env_spacing = float(os.environ.get("GO2_SPACING", "2.0"))
        self.events.push_robot = None
        r = self.commands.base_velocity.ranges
        r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (0.3, 1.0), (-0.3, 0.3), (-0.6, 0.6)
        self.commands.base_velocity.resampling_time_range = (4.0, 4.0)
        self.commands.base_velocity.debug_vis = False
        import isaaclab.sim as sim_utils

        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.13, 0.14, 0.16), roughness=0.8)
        from isaaclab_visualizers.kit import KitVisualizerCfg

        eye = tuple(float(v) for v in os.environ.get("GO2_CAM_EYE", "-34,-34,4.6").split(","))
        look = tuple(float(v) for v in os.environ.get("GO2_CAM_LOOK", "-23,-23,0.3").split(","))
        width, height = (int(v) for v in os.environ.get("GO2_CAM_SIZE", "1080x1920").split("x"))
        self.sim.visualizer_cfgs = [KitVisualizerCfg(
            headless=True, window_width=width, window_height=height, origin_type="world", eye=eye, lookat=look)]

    def play_mode(self):
        pass


gym.register(
    id="Unitree-Go2-Flat-Crowd",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:FlatCrowdCfg",
        "play_env_cfg_entry_point": f"{__name__}:FlatCrowdCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:Go2PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

if __name__ == "__main__":
    corridor_crowd.sample_actions()
    raise SystemExit(run_play_cli())
