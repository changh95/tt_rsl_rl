# SPDX-License-Identifier: BSD-3-Clause
"""Phase 8.7 device trace tests: traced `TTSAC` (`act`, `step_both`, `step_critic`) must reproduce eager `TTSAC`
BIT FOR BIT (all logged scalars and every piece of device state) on both `mse` and `categorical` critics, and survive
checkpoint `load()`.

    scripts/tt_run.sh --chips 0 --timeout 600 --tag p8st -- python -m pytest -m tt tests/tt/test_tt_sac_trace.py -s -q -p no:cacheprovider

One process = one mesh opened WITH a trace region (run this file on its own, like `test_tt_trace.py`).
"""

from __future__ import annotations

import pytest
import torch

from rsl_rl.runners import OffPolicyRunner
from rsl_rl_tt.testing.envs import make_env
from tests.tt.test_sac_host import make_sac_cfg

pytestmark = pytest.mark.tt


@pytest.fixture(scope="module")
def traced_mesh():
    from rsl_rl_tt.device import open_tray_mesh

    tm = open_tray_mesh((1, 1), trace_region_size=256 * 1024 * 1024)
    yield tm
    tm.close()


def _build(env_name: str, tmp_path, *, trace: bool, loss_type: str, seed: int = 0):
    torch.manual_seed(seed)
    env = make_env(env_name, 64, seed=seed, return_final_obs=True)
    cfg = make_sac_cfg(
        env_name,
        tt=True,
        tt_cfg={"mesh_shape": [1, 1], "trace": trace},
        critic_loss_type=loss_type,
        num_bins=51,
        num_warmup_transitions=64,
        num_steps_per_env=4,
        num_updates=4,
        batch_size=64,
        actor_update_interval=2,
        learning_rate_schedule="cosine",
        num_schedule_updates=32,
    )
    return OffPolicyRunner(env, cfg, log_dir=str(tmp_path), device="cpu")


def _host_state(alg) -> dict[str, torch.Tensor]:
    ctx = alg.ctx
    down = lambda t: ctx.download(t, op="H-6", batch_sharded=False)
    out: dict[str, torch.Tensor] = {"log_alpha": down(alg.log_alpha_dev)}
    for k, p in enumerate(alg.tt_actor.parameters()):
        out[f"actor.p.{k}"] = down(p)
    for ci, c in enumerate(alg.tt_critics):
        for k, p in enumerate(c.parameters()):
            out[f"critic.{ci}.p.{k}"] = down(p)
    for ci, tc in enumerate(alg.tt_target_critics):
        for k, p in enumerate(tc.parameters()):
            out[f"target.{ci}.p.{k}"] = down(p)
    for name, opt in (("actor", alg.actor_adam), ("critic", alg.critic_adam), ("alpha", alg.alpha_adam)):
        out[f"adam.{name}.t"] = torch.tensor(float(opt.t))
        for k, (m, v) in enumerate(zip(opt.m, opt.v)):
            out[f"adam.{name}.m.{k}"] = down(m)
            out[f"adam.{name}.v.{k}"] = down(v)
    if alg.tt_actor.normalizer is not None:
        st = alg.tt_actor.normalizer.host_stats()
        out["actor.norm.mean"], out["actor.norm.var"], out["actor.norm.count"] = st["mean"], st["var"], torch.tensor(float(st["count"]))
    for ci, (c, tc) in enumerate(zip(alg.tt_critics, alg.tt_target_critics)):
        if c.normalizer is not None:
            sc, stc = c.normalizer.host_stats(), tc.normalizer.host_stats()
            out[f"c.{ci}.norm.mean"], out[f"c.{ci}.norm.var"] = sc["mean"], sc["var"]
            out[f"tc.{ci}.norm.mean"], out[f"tc.{ci}.norm.var"] = stc["mean"], stc["var"]
    return out


def _assert_equal(sa: dict[str, torch.Tensor], sb: dict[str, torch.Tensor], label: str) -> None:
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), (
            f"{label}: {k} differs (max abs diff {float((sa[k].double() - sb[k].double()).abs().max()):.3e})"
        )


@pytest.mark.parametrize("loss_type", ["mse", "categorical"])
def test_traced_sac_is_bit_identical_to_eager(traced_mesh, loss_type, tmp_path):
    eager = _build("cartpole", tmp_path / "eager", trace=False, loss_type=loss_type, seed=3)
    traced = _build("cartpole", tmp_path / "traced", trace=True, loss_type=loss_type, seed=3)
    try:
        torch.manual_seed(2026)
        eager.learn(num_learning_iterations=4)
        torch.manual_seed(2026)
        traced.learn(num_learning_iterations=4)

        assert set(traced.alg._traces) == {"act", "step_both", "step_critic"}, f"missing traces: {traced.alg._traces}"
        ea = (tmp_path / "eager" / "metrics.csv").read_text().splitlines()
        ta = (tmp_path / "traced" / "metrics.csv").read_text().splitlines()
        cols = ea[0].split(",")
        assert cols == ta[0].split(",")
        for col in ("Loss/actor", "Loss/critic", "Loss/alpha", "Model/alpha", "Model/mean_critic_q_value", "Model/mean_policy_entropy"):
            k = cols.index(col)
            va = [r.split(",")[k] for r in ea[1:]]
            vb = [r.split(",")[k] for r in ta[1:]]
            assert va == vb, f"{loss_type}/{col}: eager {va} != traced {vb}"
        _assert_equal(_host_state(eager.alg), _host_state(traced.alg), f"sac_{loss_type}")
    finally:
        traced.alg.release_traces()


def test_traced_sac_path_survives_load(traced_mesh, tmp_path):
    """After a trace is captured, loading a checkpoint writes into persistent device buffers in place so subsequent replays stay bit-identical to eager."""
    eager = _build("tracking12", tmp_path / "e", trace=False, loss_type="categorical", seed=9)
    traced = _build("tracking12", tmp_path / "t", trace=True, loss_type="categorical", seed=9)
    try:
        torch.manual_seed(555)
        eager.learn(num_learning_iterations=2)
        torch.manual_seed(555)
        traced.learn(num_learning_iterations=2)

        ckpt = tmp_path / "saved.pt"
        traced.save(str(ckpt))

        # Corrupt traced device weights & alpha, then load checkpoint back into live traced runner
        with torch.no_grad():
            for p in traced.alg._raw_actor.parameters():
                p.zero_()
            traced.alg.log_alpha.fill_(0.0)
        traced.alg.sync_from_torch()
        traced.load(str(ckpt))

        torch.manual_seed(777)
        eager.learn(num_learning_iterations=2)
        torch.manual_seed(777)
        traced.learn(num_learning_iterations=2)
        _assert_equal(_host_state(eager.alg), _host_state(traced.alg), "sac_after_load")
    finally:
        traced.alg.release_traces()
