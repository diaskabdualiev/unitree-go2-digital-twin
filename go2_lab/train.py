"""Train a Go2 policy with the Unitree recipe on Isaac Lab 3.0.

Run from the IsaacLab folder, so that its uv environment is used:

    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run python ../go2_lab/train.py \
        --task Unitree-Go2-Velocity-Flat physics=newton_mjwarp

Results: IsaacLab/logs/rsl_rl/unitree_go2_velocity/<date>/  (model_*.pt, params/deploy.yaml)
"""

import _env  # noqa: F401  (sets sys.path and model paths)

import warp as wp

wp.config.enable_backward = False

import unitree_rl_lab.tasks  # noqa: F401, E402  (registers the Unitree-Go2-* tasks)
from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402

if __name__ == "__main__":
    _env.install_deploy_export()
    raise SystemExit(run_train_cli())
