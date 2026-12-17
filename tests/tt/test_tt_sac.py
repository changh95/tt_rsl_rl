# SPDX-License-Identifier: BSD-3-Clause
"""Phase 8.7 device tests: SAC components (`TTSquashedGaussian`, `TTQMLPModel`, on-device C51 categorical projection,
ensemble min/argmin), `TTSAC.act()`, `TTSAC.update()` parity against upstream `SAC` (both `mse` and `categorical`),
bidirectional checkpoints, TorchScript / ONNX actor export, and opt-in `bfloat16` mode.

    scripts/tt_run.sh --chips 0 --timeout 900 --tag p8s -- python -m pytest -m tt tests/tt/test_tt_sac.py -s -q -p no:cacheprovider
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import onnxruntime as ort
import pytest
import torch
from tensordict import TensorDict

from rsl_rl.algorithms import SAC
from rsl_rl.models import MLPModel, QMLPModel
from rsl_rl.modules import SquashedGaussianDistribution
from rsl_rl.runners import OffPolicyRunner
from rsl_rl.storage import ReplayBuffer
from rsl_rl_tt.sac import (
    TTQMLPModel,
    TTSAC,
    TTSquashedGaussian,
    _min_ensemble,
    _select_first_argmin,
    _stable_log_softmax,
)
from rsl_rl_tt.testing.envs import make_env
from rsl_rl_tt.testing.parity import TOLERANCES, Tol, assert_parity, compare
from rsl_rl_tt.tt_common import mask_row, pad_heads, pad_matrix, pad_up, pad_vector, stage_obs
from tests.tt.test_sac_host import make_sac_cfg

pytestmark = pytest.mark.tt

RESULTS = Path(__file__).resolve().parents[2] / ".run" / "results"
MEASURED: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _dump():
    yield
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "phase8_sac.json").write_text(json.dumps(MEASURED, indent=2, default=str))


def rec(key: str, value):
    MEASURED[key] = value
    print(f"[measure] {key}: {value}")
    return value


def dl(ctx, t, *, sharded: bool = True):
    return ctx.download(t, op="H-6", batch_sharded=sharded)


# ---- 1. Component parity: TTSquashedGaussian --------------------------------------------------------------------------------------
@pytest.mark.parametrize("dim, action_range", [(1, (-1.0, 1.0)), (1, (-2.0, 2.0)), (6, (-1.5, 2.5)), (12, (-1.0, 1.0))])
def test_squashed_gaussian_forward_and_backward_parity(tt_ctx, dim, action_range):
    torch.manual_seed(11 + dim)
    rows = 128
    dim_p = pad_up(dim)
    dist_ref = SquashedGaussianDistribution(dim, init_std=0.5, action_range=action_range)
    dist_tt = TTSquashedGaussian(tt_ctx, dist_ref)

    mlp_raw = (torch.randn(rows, 2, dim) * 1.3).detach().requires_grad_(True)
    noise = torch.randn(rows, dim)
    d_norm_act_h = torch.randn(rows, dim) * 0.1
    d_logp_h = torch.randn(rows, 1) * 0.05

    # Torch reference forward + backward
    dist_ref.update(mlp_raw)
    act_ref = dist_ref.sample(noise=noise)
    logp_ref = dist_ref.log_prob(act_ref).unsqueeze(-1)
    norm_act_ref = (act_ref - dist_ref.range_offset) / dist_ref.range_scale
    std_ref = dist_ref.std.detach()
    loss_ref = (norm_act_ref * d_norm_act_h).sum() + (logp_ref * d_logp_h).sum()
    loss_ref.backward()
    d_mean_ref, d_raw_ref = mlp_raw.grad[:, 0, :], mlp_raw.grad[:, 1, :]

    # TT forward + backward
    mlp_flat = torch.cat([mlp_raw.detach()[:, 0, :], mlp_raw.detach()[:, 1, :]], dim=1)
    mlp_dev = tt_ctx.upload(pad_heads(mlp_flat, rows, 2 * dim_p, heads=2), op="H-1", batch_sharded=True)
    noise_dev = tt_ctx.upload(pad_matrix(noise, rows, dim_p), op="H-4", batch_sharded=True)
    res = dist_tt.forward_sample(mlp_dev, noise_dev, need_logp=True)
    d_norm_dev = tt_ctx.upload(pad_matrix(d_norm_act_h, rows, dim_p), op="H-1", batch_sharded=True)
    d_logp_dev = tt_ctx.upload(d_logp_h, op="H-1", batch_sharded=True)
    d_out_dev = dist_tt.backward(res["cache"], d_norm_dev, d_logp_dev)
    d_out_h = dl(tt_ctx, d_out_dev)

    tol_tight = Tol("squashed_gaussian", rel_fro=1e-5, abs_floor_rms=1e-6)
    r_act = assert_parity(dl(tt_ctx, res["action"])[:, :dim], act_ref, tol_tight, f"sq_act d={dim}")
    r_nact = assert_parity(dl(tt_ctx, res["norm_action"])[:, :dim], norm_act_ref, tol_tight, f"sq_nact d={dim}")
    r_std = assert_parity(dl(tt_ctx, res["std"])[:, :dim], std_ref, tol_tight, f"sq_std d={dim}")
    r_lp = assert_parity(dl(tt_ctx, res["log_prob"]), logp_ref, tol_tight, f"sq_lp d={dim}")
    r_dm = assert_parity(d_out_h[:, :dim], d_mean_ref, tol_tight, f"sq_dmean d={dim}")
    r_dr = assert_parity(d_out_h[:, dim_p : dim_p + dim], d_raw_ref, tol_tight, f"sq_draw d={dim}")
    rec(f"squashed_gaussian d={dim} range={action_range}", {
        "act": r_act.rel_fro, "nact": r_nact.rel_fro, "std": r_std.rel_fro,
        "lp": r_lp.rel_fro, "d_mean": r_dm.rel_fro, "d_raw": r_dr.rel_fro,
    })


# ---- 2. Component parity: TTQMLPModel ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("obs_dim, act_dim, out_dim", [(4, 1, 1), (4, 1, 51), (24, 12, 1), (24, 12, 101)])
def test_qmlp_forward_and_backward_parity(tt_ctx, obs_dim, act_dim, out_dim):
    torch.manual_seed(23 + obs_dim + out_dim)
    rows = 128
    obs_td = TensorDict({"critic": torch.randn(rows, obs_dim)}, batch_size=[rows])
    act_h = torch.tanh(torch.randn(rows, act_dim)).detach().requires_grad_(True)
    ref = QMLPModel(obs_td, {"critic": ["critic"]}, "critic", out_dim, act_dim, hidden_dims=[64, 64], activation="elu", obs_normalization=True)
    ref.update_normalization(obs_td)
    tt_q = TTQMLPModel(tt_ctx, copy.deepcopy(ref))

    d_out_h = torch.randn(rows, out_dim) * 0.05
    y_ref = ref(obs_td, act_h)
    (y_ref * d_out_h).sum().backward()

    obs_dev = tt_ctx.upload(stage_obs(obs_td, ["critic"], pad_up(obs_dim)), op="H-1", batch_sharded=True)
    act_dev = tt_ctx.upload(pad_matrix(act_h.detach(), rows, pad_up(act_dim)), op="H-1", batch_sharded=True)
    y_dev, cache = tt_q.forward_train(obs_dev, act_dev)
    d_out_dev = tt_ctx.upload(pad_matrix(d_out_h, rows, pad_up(out_dim)), op="H-1", batch_sharded=True)
    grads, d_act_dev = tt_q.backward(cache, d_out_dev, input_grad=True)

    r_fwd = assert_parity(dl(tt_ctx, y_dev)[:, :out_dim], y_ref, TOLERANCES["mlp_forward"], f"qmlp_fwd {obs_dim}+{act_dim}->{out_dim}")
    r_dact = assert_parity(dl(tt_ctx, d_act_dev)[:, :act_dim], act_h.grad, TOLERANCES["mlp_backward"], f"qmlp_dact {obs_dim}+{act_dim}->{out_dim}")
    lin_layers = [m for m in ref.mlp if isinstance(m, torch.nn.Linear)]
    max_gw = 0.0
    for k, (lin, (dw_dev, db_dev)) in enumerate(zip(lin_layers, grads)):
        dw_h = tt_q.mlp.layers[k].weight_from_host(dl(tt_ctx, dw_dev, sharded=False))
        db_h = tt_q.mlp.layers[k].bias_from_host(dl(tt_ctx, db_dev, sharded=False))
        rw = assert_parity(dw_h, lin.weight.grad, TOLERANCES["mlp_backward"], f"qmlp_dw[{k}]")
        rb = assert_parity(db_h, lin.bias.grad, TOLERANCES["mlp_backward"], f"qmlp_db[{k}]")
        max_gw = max(max_gw, rw.rel_fro_eff, rb.rel_fro_eff)
    rec(f"qmlp {obs_dim}+{act_dim}->{out_dim}", {"fwd": r_fwd.rel_fro, "d_act": r_dact.rel_fro, "max_grad": max_gw})


# ---- 3. Component parity: C51 log_softmax, scatter_add projection, min/argmin -----------------------------------------------------
@pytest.mark.parametrize("num_bins", [51, 101])
def test_c51_log_softmax_and_projection_parity(tt_ctx, num_bins):
    torch.manual_seed(37 + num_bins)
    B = 256
    bins_p = pad_up(num_bins)
    v_min, v_max = -5.0, 5.0
    bin_vals = torch.linspace(v_min, v_max, num_bins)
    logits_h = torch.randn(B, num_bins) * 3.0
    rewards_h = torch.randn(B) * 2.0
    discounts_h = (torch.rand(B) > 0.15).float() * (0.98 ** 3)
    ent_bonus_h = torch.randn(B) * 0.2

    # Torch reference
    log_sm_ref = torch.log_softmax(logits_h, dim=-1)
    probs_ref = torch.softmax(logits_h, dim=-1)
    delta = (v_max - v_min) / (num_bins - 1)
    shifted = rewards_h[:, None] + discounts_h[:, None] * (bin_vals[None, :] - ent_bonus_h[:, None])
    pos = (shifted.clamp(v_min, v_max) - v_min) / delta
    lo = pos.floor().long().clamp(0, num_bins - 1)
    hi = (lo + 1).clamp(max=num_bins - 1)
    uw = pos - lo.float()
    tgt_ref = torch.zeros_like(probs_ref)
    tgt_ref.scatter_add_(1, lo, probs_ref * (1.0 - uw))
    tgt_ref.scatter_add_(1, hi, probs_ref * uw)

    # TT log_softmax + projection
    neg_inf = torch.zeros(1, bins_p)
    neg_inf[0, num_bins:] = -1e9
    logits_dev = tt_ctx.upload(pad_matrix(logits_h, B, bins_p), op="H-1", batch_sharded=True)
    log_sm_dev, probs_dev = _stable_log_softmax(tt_ctx, logits_dev, tt_ctx.upload(neg_inf, op="H-6", batch_sharded=False))
    r_lsm = assert_parity(dl(tt_ctx, log_sm_dev)[:, :num_bins], log_sm_ref, Tol("log_sm", rel_fro=1e-6), f"log_sm K={num_bins}")
    r_pr = assert_parity(dl(tt_ctx, probs_dev)[:, :num_bins], probs_ref, Tol("probs", rel_fro=1e-6), f"probs K={num_bins}")

    # Test _project_categorical directly via a lightweight holder
    class _ProjHolder:
        pass

    h = _ProjHolder()
    h.ctx = tt_ctx
    h.value_range = (v_min, v_max)
    h.num_bins = num_bins
    h._bin_values_dev = tt_ctx.upload(pad_vector(bin_vals, bins_p, 0.0), op="H-6", batch_sharded=False)
    h._bin_mask = tt_ctx.upload(mask_row(num_bins, bins_p), op="H-6", batch_sharded=False)
    h._proj_zeros_rm = tt_ctx.upload_rm_into(None, torch.zeros(B, bins_p), op="H-6", batch_sharded=False)

    tgt_dev = TTSAC._project_categorical(
        h,
        tt_ctx.upload(pad_matrix(probs_ref, B, bins_p), op="H-1", batch_sharded=True),
        tt_ctx.upload(rewards_h[:, None], op="H-1", batch_sharded=True),
        tt_ctx.upload(discounts_h[:, None], op="H-1", batch_sharded=True),
        tt_ctx.upload(ent_bonus_h[:, None], op="H-1", batch_sharded=True),
    )
    tgt_tt = dl(tt_ctx, tgt_dev)[:, :num_bins]
    r_proj = assert_parity(tgt_tt, tgt_ref, TOLERANCES["ppo_loss_formulas"], f"c51_proj K={num_bins}")
    # Probability mass conservation
    sum_err = float((tgt_tt.sum(dim=-1) - 1.0).abs().max())
    assert sum_err < 1e-5, f"projected probs do not sum to 1: max err {sum_err}"
    rec(f"c51 K={num_bins}", {"log_sm": r_lsm.rel_fro, "probs": r_pr.rel_fro, "proj": r_proj.rel_fro, "sum_err": sum_err})


def test_min_ensemble_and_first_argmin_tie_breaking(tt_ctx):
    """Exact tie handling for both `_min_ensemble` (equal split matching torch.min backward) and `_select_first_argmin`."""
    B = 32
    v0 = torch.tensor([1.0, 2.0, 1.0, 3.0] * 8).reshape(B, 1)
    v1 = torch.tensor([2.0, 1.0, 1.0, 1.0] * 8).reshape(B, 1)
    v2 = torch.tensor([3.0, 1.0, 1.0, 2.0] * 8).reshape(B, 1)
    o0 = torch.full((B, 32), 10.0)
    o1 = torch.full((B, 32), 20.0)
    o2 = torch.full((B, 32), 30.0)
    vs_dev = [tt_ctx.upload(v, op="H-1", batch_sharded=True) for v in (v0, v1, v2)]
    os_dev = [tt_ctx.upload(o, op="H-1", batch_sharded=True) for o in (o0, o1, o2)]

    q_min_d, ws_d = _min_ensemble(tt_ctx, vs_dev)
    sel_d = _select_first_argmin(tt_ctx, vs_dev, os_dev)

    # Torch min + autograd tie weights
    vs_ref = [v.clone().requires_grad_(True) for v in (v0, v1, v2)]
    q_min_ref = torch.stack(vs_ref).min(dim=0).values
    q_min_ref.sum().backward()
    assert torch.allclose(dl(tt_ctx, q_min_d), q_min_ref)
    for k, (wd, vr) in enumerate(zip(ws_d, vs_ref)):
        assert torch.allclose(dl(tt_ctx, wd), vr.grad, atol=1e-6), f"tie weight {k}"

    # Torch first-index argmin selection
    idx = torch.stack([v0, v1, v2]).argmin(dim=0)
    sel_ref = torch.stack([o0, o1, o2]).gather(0, idx.view(1, B, 1).expand(1, B, 32))[0]
    assert torch.equal(dl(tt_ctx, sel_d), sel_ref)


# ---- 4. Full TTSAC.act() & TTSAC.update() parity vs upstream SAC ------------------------------------------------------------------
def _build_pair(env_name: str, cfg_kwargs: dict, seed: int = 0, num_envs: int = 64):
    """Build identical upstream `OffPolicyRunner(SAC)` and `OffPolicyRunner(TTSAC)` with bit-identical initial weights."""
    torch.manual_seed(seed)
    env_ref = make_env(env_name, num_envs, seed=seed, return_final_obs=True)
    cfg_ref = make_sac_cfg(env_name, tt=False, **cfg_kwargs)
    ref = OffPolicyRunner(env_ref, cfg_ref, log_dir=None, device="cpu")

    torch.manual_seed(seed)
    env_tt = make_env(env_name, num_envs, seed=seed, return_final_obs=True)
    cfg_tt = make_sac_cfg(env_name, tt=True, **cfg_kwargs)
    tt = OffPolicyRunner(env_tt, cfg_tt, log_dir=None, device="cpu")
    return ref, env_ref, tt, env_tt


def _copy_replay_state(src: SAC, dst: SAC) -> None:
    """Copy replay buffer + return-normalizer + step counters from `src` to `dst` so both update on identical data."""
    s_buf, d_buf = src.storage, dst.storage
    d_buf.num_steps = s_buf.num_steps
    d_buf.step = s_buf.step
    d_buf._num_steps_tensor.copy_(s_buf._num_steps_tensor)
    d_buf._step_tensor.copy_(s_buf._step_tensor)
    d_buf.observations = s_buf.observations.clone()
    d_buf.next_observations = s_buf.next_observations.clone()
    d_buf.actions = s_buf.actions.clone()
    d_buf.rewards = s_buf.rewards.clone()
    d_buf.dones = s_buf.dones.clone()
    d_buf.terminated = s_buf.terminated.clone()
    dst._num_steps_since_update = src._num_steps_since_update
    dst.num_env_steps = src.num_env_steps
    dst._returns.copy_(src._returns)
    dst._max_abs_return.copy_(src._max_abs_return)
    if src._return_history is not None and dst._return_history is not None:
        dst._return_history.copy_(src._return_history)
    dst._return_normalizer.load_state_dict(copy.deepcopy(src._return_normalizer.state_dict()))


@pytest.mark.parametrize("exploration_type", ["gaussian", "held"])
def test_act_parity_across_warmup_and_exploration(tt_mesh, exploration_type):
    ref, env_ref, tt, env_tt = _build_pair(
        "cartpole",
        dict(exploration_type=exploration_type, num_warmup_transitions=64, critic_loss_type="mse"),
        seed=5,
        num_envs=64,
    )
    ref.alg.train_mode()
    tt.alg.train_mode()
    obs = env_ref.get_observations()
    for step in range(4):
        state = torch.get_rng_state()
        a_ref = ref.alg.act(obs)
        torch.set_rng_state(state)
        a_tt = tt.alg.act(obs)
        if step == 0:
            # Uniform warm-up: bit-identical
            assert torch.equal(a_tt, a_ref), f"warm-up actions differ on step {step}"
        else:
            assert_parity(a_tt, a_ref, TOLERANCES["mlp_forward"], f"act {exploration_type} step={step}")
        obs_next, rew, done, ext = env_ref.step(a_ref)
        ref.alg.process_env_step(obs_next, rew, done, ext)
        tt.alg.process_env_step(obs_next, rew, done, ext)
        obs = obs_next


@pytest.mark.parametrize(
    "env_name, loss_type, extra",
    [
        ("cartpole", "mse", dict(actor_update_interval=1, reward_normalization=False, obs_normalization=True, max_grad_norm=None)),
        ("cartpole", "categorical", dict(num_bins=51, actor_update_interval=2, reward_normalization=True, obs_normalization=True, max_grad_norm=1.0)),
        ("tracking12", "mse", dict(actor_update_interval=2, reward_normalization=True, obs_normalization=True, num_critics=3, learning_rate_schedule="cosine", num_schedule_updates=20)),
        ("tracking12", "categorical", dict(num_bins=101, actor_update_interval=1, reward_normalization=True, obs_normalization=True, max_grad_norm=1.0)),
    ],
)
def test_sac_update_parity_against_upstream(tt_mesh, env_name, loss_type, extra):
    """Full `TTSAC.update()` vs upstream `SAC.update()` from identical weights, replay buffer, and RNG stream."""
    cfg_kw = dict(
        critic_loss_type=loss_type,
        num_steps_per_env=8,
        num_updates=4,
        batch_size=64,
        num_warmup_transitions=128,
        replay_buffer_capacity=4096,
        **extra,
    )
    ref, env_ref, tt, _ = _build_pair(env_name, cfg_kw, seed=17, num_envs=64)
    ref.alg.train_mode()
    tt.alg.train_mode()

    # Collect 8 env steps (512 transitions >= 128 warmup) using upstream and clone exact replay buffer into TT
    torch.manual_seed(101)
    obs = env_ref.get_observations()
    with torch.inference_mode():
        for _ in range(8):
            act = ref.alg.act(obs)
            obs, rew, done, ext = env_ref.step(act)
            ref.alg.process_env_step(obs, rew, done, ext)
    _copy_replay_state(ref.alg, tt.alg)

    # Probe batch for function-space deviation measurement
    eval_obs = ref.alg.storage.observations[0]
    eval_act = torch.tanh(torch.randn(eval_obs.batch_size[0], env_ref.num_actions))
    with torch.no_grad():
        init_actor_out = ref.alg._raw_actor(eval_obs, stochastic_output=False).clone()
        init_q_outs = [c(eval_obs, eval_act).clone() for c in ref.alg._raw_critics]
        init_tq_outs = [c(eval_obs, eval_act).clone() for c in ref.alg.target_critics]

    # Run 2 consecutive updates with identical RNG state (covers both normalizer sync & phase wraparound)
    for upd_i in range(2):
        rng_state = torch.get_rng_state()
        l_ref, s_ref = ref.alg.update()
        torch.set_rng_state(rng_state)
        l_tt, s_tt = tt.alg.update()

        assert set(l_tt) == set(l_ref), f"loss keys {set(l_tt)} != {set(l_ref)}"
        assert set(s_tt) == set(s_ref), f"stat keys {set(s_tt)} != {set(s_ref)}"
        for k in l_ref:
            assert math.isfinite(l_tt[k]), f"non-finite loss {k}"
            assert_parity(torch.tensor([l_tt[k]]), torch.tensor([l_ref[k]]), Tol(f"loss.{k}", rel_fro=2e-2, abs_floor_rms=5e-3), f"{env_name}/{loss_type}/u{upd_i}/loss.{k}")
        for k in s_ref:
            if k == "Model/mean_policy_std":
                continue  # refreshed on act()
            assert_parity(torch.tensor([s_tt[k]]), torch.tensor([s_ref[k]]), Tol(f"stat.{k}", rel_fro=2e-2, abs_floor_rms=5e-3), f"{env_name}/{loss_type}/u{upd_i}/stat.{k}")

    # Sync TT mirrors and check function-space actor, critic, target-critic, log_alpha, and normalizer parity
    tt.alg.sync_to_torch(optimizer=True)
    assert_parity(tt.alg.log_alpha.reshape(1), ref.alg.log_alpha.reshape(1), Tol("log_alpha", rel_fro=1e-3, abs_floor_rms=1e-4), f"{env_name}/{loss_type}/log_alpha")

    if extra.get("obs_normalization", True):
        assert_parity(tt.alg._raw_actor.obs_normalizer._mean, ref.alg._raw_actor.obs_normalizer._mean, TOLERANCES["normalizer_update"], "actor_norm_mean")
        assert_parity(tt.alg._raw_actor.obs_normalizer._var, ref.alg._raw_actor.obs_normalizer._var, TOLERANCES["normalizer_update"], "actor_norm_var")
        assert_parity(tt.alg.target_critics[0].obs_normalizer._mean, ref.alg.target_critics[0].obs_normalizer._mean, TOLERANCES["normalizer_update"], "tgt_norm_mean")

    with torch.no_grad():
        ref_actor_out = ref.alg._raw_actor(eval_obs, stochastic_output=False)
        tt_actor_out = tt.alg._raw_actor(eval_obs, stochastic_output=False)
        actor_step = float((ref_actor_out - init_actor_out).norm())
        actor_dev = float((tt_actor_out - ref_actor_out).norm()) / max(actor_step, 1e-6)
        assert actor_dev < 0.08, f"{env_name}/{loss_type}: actor function-space deviation {actor_dev:.3e} >= 0.08"

        c_devs, tc_devs = [], []
        for k in range(len(ref.alg._raw_critics)):
            rq = ref.alg._raw_critics[k](eval_obs, eval_act)
            tq = tt.alg._raw_critics[k](eval_obs, eval_act)
            c_devs.append(float((tq - rq).norm()) / max(float((rq - init_q_outs[k]).norm()), 1e-6))

            rtq = ref.alg.target_critics[k](eval_obs, eval_act)
            ttq = tt.alg.target_critics[k](eval_obs, eval_act)
            tc_devs.append(float((ttq - rtq).norm()) / max(float((rtq - init_tq_outs[k]).norm()), 1e-6))

        assert max(c_devs) < 0.08, f"{env_name}/{loss_type}: critic function-space deviation {c_devs}"
        assert max(tc_devs) < 0.08, f"{env_name}/{loss_type}: target critic function-space deviation {tc_devs}"

    rec(f"sac_update {env_name}/{loss_type}", {
        "actor_dev": round(actor_dev, 5),
        "critic_dev": round(max(c_devs), 5),
        "target_dev": round(max(tc_devs), 5),
        "losses_tt": {k: round(v, 5) for k, v in l_tt.items()},
        "losses_ref": {k: round(v, 5) for k, v in l_ref.items()},
    })


# ---- 5. Bidirectional checkpoints + TorchScript JIT & ONNX export -----------------------------------------------------------------
@pytest.mark.parametrize("loss_type", ["mse", "categorical"])
def test_bidirectional_checkpoint_and_jit_onnx_export(tt_mesh, loss_type, tmp_path):
    cfg_kw = dict(critic_loss_type=loss_type, num_bins=51, num_warmup_transitions=64, num_steps_per_env=4, num_updates=4, batch_size=32, actor_update_interval=1)
    torch.manual_seed(77)
    env = make_env("tracking12", 64, seed=77, return_final_obs=True)
    tt_runner = OffPolicyRunner(env, make_sac_cfg("tracking12", tt=True, **cfg_kw), log_dir=str(tmp_path / "tt"), device="cpu")
    tt_runner.learn(num_learning_iterations=3)

    ckpt_path = tmp_path / f"tt_{loss_type}.pt"
    tt_runner.save(str(ckpt_path))

    # 5a. TT checkpoint -> upstream OffPolicyRunner (exact weights, target critics, log_alpha, all 3 Adam moments, counters)
    env_up = make_env("tracking12", 64, seed=77, return_final_obs=True)
    up_runner = OffPolicyRunner(env_up, make_sac_cfg("tracking12", tt=False, **cfg_kw), log_dir=str(tmp_path / "up"), device="cpu")
    up_runner.load(str(ckpt_path))
    assert up_runner.current_learning_iteration == tt_runner.current_learning_iteration
    assert up_runner.alg.num_critic_updates == tt_runner.alg.num_critic_updates
    assert torch.equal(up_runner.alg.log_alpha, tt_runner.alg.log_alpha)
    for k, v in tt_runner.alg._raw_actor.state_dict().items():
        assert torch.equal(up_runner.alg._raw_actor.state_dict()[k], v), f"actor.{k}"
    for k, v in tt_runner.alg.target_critics.state_dict().items():
        assert torch.equal(up_runner.alg.target_critics.state_dict()[k], v), f"target_critics.{k}"
    for opt_name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
        s_up = getattr(up_runner.alg, opt_name).state_dict()["state"]
        s_tt = getattr(tt_runner.alg, opt_name).state_dict()["state"]
        assert s_up.keys() == s_tt.keys() and len(s_up) > 0
        for pid in s_up:
            for field in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(s_up[pid][field], s_tt[pid][field]), f"{opt_name}[{pid}].{field}"

    # 5b. Upstream checkpoint -> fresh TT runner
    up_runner.learn(num_learning_iterations=2)
    up_ckpt = tmp_path / f"up_{loss_type}.pt"
    up_runner.save(str(up_ckpt))
    env_tt2 = make_env("tracking12", 64, seed=77, return_final_obs=True)
    tt_runner2 = OffPolicyRunner(env_tt2, make_sac_cfg("tracking12", tt=True, **cfg_kw), log_dir=str(tmp_path / "tt2"), device="cpu")
    tt_runner2.load(str(up_ckpt))
    tt_runner2.alg._actor_stale = tt_runner2.alg._critic_stale = tt_runner2.alg._optimizer_stale = True
    tt_runner2.alg.sync_to_torch(optimizer=True)
    assert torch.equal(tt_runner2.alg.log_alpha, up_runner.alg.log_alpha)
    for k, v in up_runner.alg._raw_actor.state_dict().items():
        assert torch.equal(tt_runner2.alg._raw_actor.state_dict()[k], v), f"roundtrip actor.{k}"

    # 5c. TorchScript JIT & ONNX actor export parity
    export_dir = tmp_path / f"export_{loss_type}"
    tt_runner.export_policy_to_jit(str(export_dir), "policy.pt")
    tt_runner.export_policy_to_onnx(str(export_dir), "policy.onnx")
    obs_eval = env.get_observations()
    obs_cat = obs_eval["policy"]
    with torch.no_grad():
        pol = tt_runner.get_inference_policy(device="cpu")
        y_pol = pol(obs_eval)
        y_jit = torch.jit.load(str(export_dir / "policy.pt"))(obs_cat)
    sess = ort.InferenceSession(str(export_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
    y_onnx = torch.from_numpy(sess.run(None, {"obs": obs_cat[:1].numpy()})[0])
    assert torch.allclose(y_jit, y_pol, atol=1e-6), f"JIT max diff {(y_jit - y_pol).abs().max():.3e}"
    assert torch.allclose(y_onnx, y_pol[:1], atol=1e-5), f"ONNX max diff {(y_onnx - y_pol[:1]).abs().max():.3e}"


# ---- 6. Opt-in bfloat16 SAC smoke test --------------------------------------------------------------------------------------------
def test_sac_bfloat16_smoke(tt_mesh, tmp_path):
    torch.manual_seed(99)
    env = make_env("pendulum", 64, seed=99, return_final_obs=True)
    cfg = make_sac_cfg(
        "pendulum",
        tt=True,
        tt_cfg={"mesh_shape": [1, 1], "trace": False, "dtype": "bfloat16"},
        critic_loss_type="categorical",
        num_bins=51,
        num_warmup_transitions=64,
        num_steps_per_env=4,
        num_updates=4,
        batch_size=64,
    )
    runner = OffPolicyRunner(env, cfg, log_dir=str(tmp_path), device="cpu")
    runner.learn(num_learning_iterations=4)
    assert runner.alg.num_critic_updates == 16
    runner.alg.sync_to_torch(optimizer=True)
    assert torch.isfinite(runner.alg.log_alpha).all()
    for p in runner.alg._raw_actor.parameters():
        assert torch.isfinite(p).all()
