"""Shared setup for go2_lab scripts: make the Unitree recipe importable and point it at the Go2 model."""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)

sys.path.insert(0, os.path.join(ROOT, "source", "unitree_rl_lab"))
os.environ.setdefault("UNITREE_MODEL_DIR", os.path.join(PROJECT, "third_party", "unitree_model"))
os.environ.setdefault("UNITREE_ROS_DIR", os.path.join(PROJECT, "third_party", "unitree_ros"))


def install_deploy_export():
    """Write Unitree's ``params/deploy.yaml`` next to every run that Isaac Lab trains or plays.

    ``go2_ctrl`` reads joint order, PD gains, action scale and observation layout from that file.
    Isaac Lab's own train/play commands do not know about it, so the runner factory they call is
    wrapped here. ``play`` additionally exports ``exported/policy.onnx`` by itself.
    """
    from isaaclab_rl.entrypoints.backends import play_rsl_rl, train_rsl_rl

    def wrap(module):
        original = module.create_rsl_rl_runner

        def create_runner(env, agent_cfg, *args, log_dir=None, **kwargs):
            # Imported here, not at the top: this module pulls in USD (pxr). If pxr is loaded before
            # Isaac Sim starts (--viz kit, PhysX), Isaac Sim cannot load its own USD libraries and exits.
            from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

            target = log_dir or getattr(env.unwrapped.cfg, "log_dir", None)
            if target:
                export_deploy_cfg(env.unwrapped, target)
                print(f"[go2_lab] wrote {os.path.join(target, 'params', 'deploy.yaml')}")
            if log_dir is not None:
                kwargs["log_dir"] = log_dir
            return original(env, agent_cfg, *args, **kwargs)

        module.create_rsl_rl_runner = create_runner

    wrap(train_rsl_rl)
    wrap(play_rsl_rl)
