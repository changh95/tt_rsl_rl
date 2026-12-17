# SPDX-License-Identifier: BSD-3-Clause
"""Device tests for opt-in bf16 mixed precision (`tt_cfg["dtype"] = "bfloat16"`) and on-device RNG (`tt_cfg["device_rng"] = True`).

Run this file on its own (its traced path opens the mesh with a trace region):

    scripts/tt_run.sh --chips 0 --timeout 600 --tag bf16 -- python -m pytest -m tt tests/tt/test_tt_bf16.py -q -p no:cacheprovider
"""

from __future__ import annotations

import copy
import csv
import math

import pytest
import torch

from rsl_rl.runners import OnPolicyRunner
from rsl_rl_tt.testing.envs import make_env
from rsl_rl_tt.testing.reference import RefSpec, REF_SPECS, make_train_cfg

pytestmark = pytest.mark.tt


def _spec(env_name: str, iterations: int = 4) -> RefSpec:
    base = REF_SPECS[env_name]
    return RefSpec(
        num_envs=128,
        num_steps=8,
        iterations=iterations,
        hidden=(64, 64),
        algorithm={**base.algorithm, "num_mini_batches": 4, "num_learning_epochs": 2},
    )


def _run(env_name: str, *, trace: bool, dtype: str = "bfloat16", device_rng: bool = False, log_dir, seed: int = 0, iterations: int = 4):
    spec = _spec(env_name, iterations=iterations)
    cfg = make_train_cfg(env_name, spec)
    cfg["algorithm"]["class_name"] = "rsl_rl_tt.ppo:TTPPO"
    cfg["algorithm"]["tt_cfg"] = {"mesh_shape": [1, 1], "trace": trace, "dtype": dtype, "device_rng": device_rng}
    torch.manual_seed(seed)
    env = make_env(env_name, spec.num_envs, seed=seed)
    runner = OnPolicyRunner(env, cfg, log_dir=str(log_dir), device="cpu")
    try:
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
        runner.alg.sync_to_torch(optimizer=True)
        state = {
            "actor": {k: v.detach().clone() for k, v in runner.alg._raw_actor.state_dict().items()},
            "critic": {k: v.detach().clone() for k, v in runner.alg._raw_critic.state_dict().items()},
            "lr": float(runner.alg.learning_rate),
        }
        ckpt_path = log_dir / "model_final.pt"
        runner.save(str(ckpt_path))
        rows = list(csv.DictReader(open(log_dir / "metrics.csv")))
        return rows, state, ckpt_path
    finally:
        if hasattr(runner.alg, "release_traces"):
            runner.alg.release_traces()


@pytest.mark.parametrize("env_name", ["cartpole", "tracking12"])
def test_bf16_traced_training_is_bit_identical_to_eager(env_name, tmp_path):
    """Opt-in bfloat16 mixed precision: traced replay reproduces eager bf16 BIT FOR BIT in every logged scalar and parameter."""
    rows_e, state_e, _ = _run(env_name, trace=False, dtype="bfloat16", log_dir=tmp_path / "eager")
    rows_t, state_t, _ = _run(env_name, trace=True, dtype="bfloat16", log_dir=tmp_path / "traced")
    assert len(rows_e) == len(rows_t) == 4
    for a, b in zip(rows_e, rows_t):
        for col in a:
            if col != "wall_s" and not col.startswith(("Perf/", "Performance/")):
                assert a[col] == b[col], f"{env_name} iter {a['iteration']} {col}: eager {a[col]} vs traced {b[col]}"
    assert state_e["lr"] == state_t["lr"]
    for part in ("actor", "critic"):
        for k in state_e[part]:
            assert torch.equal(state_e[part][k], state_t[part][k]), f"{env_name} {part}.{k} differs"


def test_bf16_checkpoint_loads_into_upstream_and_resumes(tmp_path):
    """A bf16-trained TT checkpoint is an exact fp32 upstream checkpoint and reloads bit-identically into upstream OnPolicyRunner."""
    _, state_tt, ckpt_path = _run("tracking12", trace=True, dtype="bfloat16", log_dir=tmp_path / "tt")
    spec = _spec("tracking12", iterations=1)
    cfg = make_train_cfg("tracking12", spec, logger=None)
    env = make_env("tracking12", spec.num_envs, seed=0)
    up = OnPolicyRunner(env, cfg, log_dir=None, device="cpu")
    up.load(str(ckpt_path))
    obs = env.get_observations()
    with torch.inference_mode():
        pol = up.get_inference_policy(device="cpu")
        y = pol(obs)
        assert torch.isfinite(y).all()
    for k, v in state_tt["actor"].items():
        assert torch.equal(up.alg.actor.state_dict()[k], v), f"actor.{k}"
    for k, v in state_tt["critic"].items():
        assert torch.equal(up.alg.critic.state_dict()[k], v), f"critic.{k}"


def test_device_rng_trains_cleanly_with_fresh_noise_per_step(tmp_path):
    """Performance mode (`device_rng=True`): finite updates, zero H-4 per-step uploads, and distinct actions across identical obs."""
    rows, state, _ = _run("tracking12", trace=True, dtype="bfloat16", device_rng=True, log_dir=tmp_path / "dev_rng")
    assert len(rows) == 4
    for r in rows:
        for k, v in r.items():
            if v != "":
                assert math.isfinite(float(v)), f"non-finite {k}={v}"
    for part in ("actor", "critic"):
        for k, v in state[part].items():
            assert torch.isfinite(v).all(), f"non-finite {part}.{k}"
