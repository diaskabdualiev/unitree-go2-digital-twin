# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO settings from the Unitree recipe, written in the Isaac Lab 3.0 / RSL-RL 5 config format."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    # The Unitree recipe ships 50000 ("train until you stop it"). 2000 is a local default;
    # override with --max_iterations. A checkpoint is saved every `save_interval` iterations.
    max_iterations = 2000
    save_interval = 100
    experiment_name = "unitree_velocity"
    # Symmetric actor-critic, as in the Unitree recipe: both networks read the "policy" group.
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2PPORunnerCfg(BasePPORunnerCfg):
    # go2_ctrl looks for policies in logs/rsl_rl/unitree_go2_velocity/<run>/
    experiment_name = "unitree_go2_velocity"
