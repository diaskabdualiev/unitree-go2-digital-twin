"""Watch a trained Go2 policy and export it for the Unitree controller.

Run from the IsaacLab folder:

    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run python ../go2_lab/play.py \
        --task Unitree-Go2-Velocity-Flat --checkpoint latest --viz newton_gl physics=newton_mjwarp

Writes next to the checkpoint: exported/policy.onnx and params/deploy.yaml (what go2_ctrl loads).
"""

import _env  # noqa: F401  (sets sys.path and model paths)

import warp as wp

wp.config.enable_backward = False

import unitree_rl_lab.tasks  # noqa: F401, E402  (registers the Unitree-Go2-* tasks)
from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402

if __name__ == "__main__":
    _env.install_deploy_export()
    raise SystemExit(run_play_cli())
