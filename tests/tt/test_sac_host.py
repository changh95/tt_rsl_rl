# SPDX-License-Identifier: BSD-3-Clause
"""Host-only tests for Phase 8.7 SAC (`rsl_rl_tt.sac`): lazy import, upstream OffPolicyRunner + SAC on CPU test envs,
and TTSAC scope-refusal guards (all run without opening any TT device)."""

from __future__ import annotations

import sys
import torch
import pytest

from rsl_rl.runners import OffPolicyRunner
from rsl_rl_tt.testing.envs import make_env
from rsl_rl_tt.testing.reference import CSV_LOGGER


def make_sac_cfg(
    env_name: str = "cartpole",
    *,
    num_steps_per_env: int = 8,
    num_updates: int = 4,
    batch_size: int = 64,
    num_warmup_transitions: int = 128,
    replay_buffer_capacity: int = 4096,
    critic_loss_type: str = "categorical",
    num_bins: int = 51,
    value_range: tuple[float, float] = (-5.0, 5.0),
    num_critics: int = 2,
    actor_update_interval: int = 2,
    exploration_type: str = "held",
    reward_normalization: bool = True,
    obs_normalization: bool = True,
    hidden_dims: list[int] | None = None,
    activation: str = "elu",
    action_range: tuple[float, float] = (-1.0, 1.0),
    max_grad_norm: float | None = 1.0,
    learning_rate_schedule: str = "constant",
    num_schedule_updates: int | None = None,
    tt: bool = False,
    tt_cfg: dict | None = None,
) -> dict:
    h = list(hidden_dims or [64, 64])
    obs_groups = {"actor": ["policy"], "critic": ["privileged"]} if env_name == "tracking12" else {"actor": ["policy"], "critic": ["policy"]}
    alg: dict = {
        "class_name": "rsl_rl_tt.sac:TTSAC" if tt else "SAC",
        "num_updates": num_updates,
        "batch_size": batch_size,
        "num_return_steps": 3,
        "gamma": 0.98,
        "tau": 0.01,
        "actor_update_interval": actor_update_interval,
        "num_warmup_transitions": num_warmup_transitions,
        "replay_buffer_capacity": replay_buffer_capacity,
        "num_critics": num_critics,
        "actor_learning_rate": 3e-4,
        "critic_learning_rate": 3e-4,
        "alpha_learning_rate": 3e-4,
        "max_grad_norm": max_grad_norm,
        "init_alpha": 0.05,
        "critic_loss_type": critic_loss_type,
        "num_bins": num_bins,
        "value_range": value_range,
        "reward_normalization": reward_normalization,
        "exploration_type": exploration_type,
        "learning_rate_schedule": learning_rate_schedule,
        "num_schedule_updates": num_schedule_updates,
    }
    if tt:
        alg["tt_cfg"] = dict(tt_cfg or {"mesh_shape": [1, 1], "trace": False})
    return {
        "num_steps_per_env": num_steps_per_env,
        "save_interval": 1000,
        "logger": CSV_LOGGER,
        "obs_groups": obs_groups,
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": h,
            "activation": activation,
            "obs_normalization": obs_normalization,
            "distribution_cfg": {
                "class_name": "SquashedGaussianDistribution",
                "init_std": 0.5,
                "action_range": action_range,
            },
        },
        "critic": {
            "class_name": "QMLPModel",
            "hidden_dims": h,
            "activation": activation,
            "obs_normalization": obs_normalization,
        },
        "algorithm": alg,
    }


def test_ttsac_is_importable_without_ttnn():
    import rsl_rl_tt.sac  # noqa: F401

    assert "ttnn" not in sys.modules


@pytest.mark.parametrize("name", ["cartpole", "pendulum", "tracking12"])
@pytest.mark.parametrize("loss_type", ["mse", "categorical"])
def test_upstream_sac_runs_on_test_envs(name, loss_type, tmp_path):
    torch.manual_seed(0)
    env = make_env(name, 32, seed=0, return_final_obs=True)
    cfg = make_sac_cfg(name, critic_loss_type=loss_type, num_warmup_transitions=64, num_steps_per_env=4, num_updates=2, batch_size=32)
    runner = OffPolicyRunner(env, cfg, log_dir=str(tmp_path), device="cpu")
    runner.learn(num_learning_iterations=3)
    assert runner.alg.num_critic_updates == 6


@pytest.mark.parametrize(
    "override, match",
    [
        ({"multi_gpu_cfg": {"global_rank": 0, "world_size": 2}}, "multi-chip"),
        ({"optimizer": "adamw"}, "Adam only"),
        ({"weight_decay": 1e-4}, "weight_decay"),
        ({"use_mixed_precision": True}, "bfloat16"),
        ({"use_cuda_graph": True}, "trace"),
        ({"symmetry_cfg": {"use_data_augmentation": True, "data_augmentation_func": lambda **k: (k["obs"], k["actions"])}}, "symmetry_cfg"),
    ],
)
def test_ttsac_refuses_unsupported_algorithm_options_before_opening_device(override, match):
    from rsl_rl.models import MLPModel, QMLPModel
    from rsl_rl.storage import ReplayBuffer
    from rsl_rl_tt.sac import TTSAC

    env = make_env("cartpole", 32, seed=0, return_final_obs=True)
    obs = env.get_observations()
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(obs, groups, "actor", env.num_actions, hidden_dims=[32], distribution_cfg={"class_name": "SquashedGaussianDistribution"})
    critics = [QMLPModel(obs, groups, "critic", 1, env.num_actions, hidden_dims=[32]) for _ in range(2)]
    storage = ReplayBuffer(32, 1024)
    with pytest.raises(NotImplementedError, match=match):
        TTSAC(actor, critics, storage, critic_loss_type="mse", **override)


def test_ttsac_refuses_residual_mlp_and_multichip_before_opening_device():
    from rsl_rl.models import MLPModel, QMLPModel
    from rsl_rl.storage import ReplayBuffer
    from rsl_rl_tt.sac import TTSAC

    env = make_env("cartpole", 32, seed=0, return_final_obs=True)
    obs = env.get_observations()
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor_res = MLPModel(
        obs, groups, "actor", env.num_actions,
        network_cfg={"class_name": "ResidualMLP", "hidden_dim": 32, "num_blocks": 1, "expansion": 2},
        distribution_cfg={"class_name": "SquashedGaussianDistribution"},
    )
    critics = [QMLPModel(obs, groups, "critic", 1, env.num_actions, hidden_dims=[32]) for _ in range(2)]
    storage = ReplayBuffer(32, 1024)
    with pytest.raises(NotImplementedError, match="BatchNorm"):
        TTSAC(actor_res, critics, storage, critic_loss_type="mse")

    actor_plain = MLPModel(obs, groups, "actor", env.num_actions, hidden_dims=[32], distribution_cfg={"class_name": "SquashedGaussianDistribution"})
    with pytest.raises(NotImplementedError, match="single-chip"):
        TTSAC(actor_plain, critics, storage, critic_loss_type="mse", tt_cfg={"mesh_shape": [1, 2]})
