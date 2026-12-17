# SPDX-License-Identifier: BSD-3-Clause
"""`TTSAC`: Soft Actor-Critic (with optional FlashSAC categorical critics, reward normalization, and held exploration) on Tenstorrent Blackhole (Phase 8.7).

Injection into the UNMODIFIED upstream `OffPolicyRunner` (no upstream patch):

    cfg["algorithm"]["class_name"] = "rsl_rl_tt.sac:TTSAC"
    cfg["algorithm"]["tt_cfg"] = {"mesh_shape": [1, 1], "trace": True}

Everything on the neural-network & optimization side runs on the device (traced when `trace=True`):
  * actor `MLPModel` + `SquashedGaussianDistribution` (forward, exact fp32 softplus log-det, reparameterized 6-op VJP);
  * ensemble of `N >= 2` `QMLPModel` online critics + `N` target critics (MSE or FlashSAC C51 categorical distributional loss
    with exact on-device `ttnn.scatter_add` projection and stable `log_softmax`);
  * learnable entropy temperature `log_alpha`, 3 device `TTAdam` optimizers (actor, critics, alpha), optional grad clipping,
    cosine/constant LR schedules (device tensors), Polyak target critic updates, and empirical observation normalizers.

The off-policy `ReplayBuffer` ring storage, n-step window sampling, and return-normalizer tracking stay on the host (allow-list
entry H-11, `docs/porting/DECISIONS.md`) so replay capacity is bounded by host RAM and sampled batches match upstream bit for bit.
Checkpoints (`save()` / `load()`) are bidirectionally compatible with upstream `OffPolicyRunner` (including all 3 optimizers'
Adam moments, target critics, `log_alpha`, return normalizer, and TorchScript / ONNX actor export).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from tensordict import TensorDict

from rsl_rl.algorithms import SAC
from rsl_rl.modules import SquashedGaussianDistribution
from rsl_rl_tt.device import acquire_tray_mesh
from rsl_rl_tt.modules import HALF_LOG_2PI, TTEmpiricalNormalization, TTMLP, TTMLPModel
from rsl_rl_tt.optim import TTAdam, clip_grad_norm
from rsl_rl_tt.traced import CAPTURED_TRACES as _CAPTURED_TRACES, TraceMixin
from rsl_rl_tt.tt_common import (
    TILE,
    LazyPolicyProxy,
    SectionTimer,
    TTContext,
    mask_row,
    pad_matrix,
    pad_up,
    pad_vector,
    stage_obs,
    unit_row,
)

LOG_2 = math.log(2.0)


# -- device-side SAC distribution & Q-network ---------------------------------------------------------------------------------------
class TTSquashedGaussian:
    """Device counterpart of `SquashedGaussianDistribution` (two-head actor output `[mean | raw_log_std]`).

    Uses exact fp32 `softplus(x) = relu(x) + log(1 + exp(-|x|))` (never `ttnn.softplus`, which loses precision at large
    negative inputs, ADR-0001) and the exact 6-op reparameterized VJP w.r.t. `[mean | raw_log_std]`.
    """

    def __init__(self, ctx: TTContext, mirror: SquashedGaussianDistribution) -> None:
        if not isinstance(mirror, SquashedGaussianDistribution):
            raise NotImplementedError(f"TTSAC requires SquashedGaussianDistribution, got {type(mirror).__name__}")
        self.ctx, self.mirror = ctx, mirror
        self.dim = int(mirror.output_dim)
        self.dim_p = pad_up(self.dim)
        self.log_std_min = float(mirror.log_std_range[0])
        self.log_std_max = float(mirror.log_std_range[1])
        self.log_std_half_span = 0.5 * (self.log_std_max - self.log_std_min)

        scale_1d = mirror.range_scale.detach().to(torch.float32).expand(self.dim)
        offset_1d = mirror.range_offset.detach().to(torch.float32).expand(self.dim)
        self.mask = ctx.upload(mask_row(self.dim, self.dim_p), op="H-6", batch_sharded=False)
        self.range_scale = ctx.upload(pad_vector(scale_1d, self.dim_p, 1.0), op="H-6", batch_sharded=False)
        self.range_offset = ctx.upload(pad_vector(offset_1d, self.dim_p, 0.0), op="H-6", batch_sharded=False)
        self.log_scale_sum = float(torch.log(scale_1d).sum().item())

    def forward_sample(self, mlp_out: Any, noise: Any, *, need_logp: bool = True) -> dict[str, Any]:
        """Reparameterized sample from `[mean | raw_log_std]` (`[rows, 2 * dim_p]`) and standard normal `noise` (`[rows, dim_p]`)."""
        ttnn = self.ctx.ttnn
        cfg = self.ctx.compute_cfg_fp32
        p = self.dim_p
        mean = mlp_out[:, :p]
        raw = mlp_out[:, p : 2 * p]
        tanh_raw = ttnn.tanh(raw)
        log_std = ttnn.add(ttnn.multiply(ttnn.add(tanh_raw, 1.0), self.log_std_half_span), self.log_std_min)
        std = ttnn.exp(log_std)
        u = ttnn.add(mean, ttnn.multiply(std, noise))
        t = ttnn.tanh(u)
        norm_action = ttnn.multiply(t, self.mask)
        action = ttnn.multiply(ttnn.add(self.range_offset, ttnn.multiply(self.range_scale, t)), self.mask)
        out: dict[str, Any] = {"action": action, "norm_action": norm_action, "std": ttnn.multiply(std, self.mask)}
        if need_logp:
            # Exact fp32 softplus(-2 u) = relu(-2 u) + log(1 + exp(-|-2 u|))
            x = ttnn.multiply(u, -2.0)
            sp = ttnn.add(ttnn.relu(x), ttnn.log(ttnn.add(ttnn.exp(ttnn.neg(ttnn.abs(x))), 1.0)))
            log_det = ttnn.multiply(ttnn.subtract(ttnn.subtract(LOG_2, u), sp), 2.0)
            # Reparameterized Normal.log_prob(mean + std * eps; mean, std) = -0.5 * eps^2 - log_std - 0.5 * log(2 pi)
            gauss_lp = ttnn.subtract(ttnn.subtract(ttnn.multiply(ttnn.square(noise), -0.5), log_std), HALF_LOG_2PI)
            per_dim = ttnn.multiply(ttnn.subtract(gauss_lp, log_det), self.mask)
            log_prob = ttnn.subtract(ttnn.sum(per_dim, dim=-1, keepdim=True, compute_kernel_config=cfg), self.log_scale_sum)
            out["log_prob"] = log_prob
            out["cache"] = (t, tanh_raw, std, noise)
        return out

    def backward(self, cache: tuple, d_norm_action: Any, d_log_prob: Any) -> Any:
        """Exact VJP of `forward_sample` w.r.t. `[mean | raw_log_std]` (`[rows, 2 * dim_p]`).

        `d_norm_action`: `[rows, dim_p]` gradient w.r.t. `norm_action = tanh(u)`;
        `d_log_prob`: `[1, 1]` or `[rows, 1]` gradient w.r.t. `log_prob`.
        """
        ttnn = self.ctx.ttnn
        t, tanh_raw, std, noise = cache
        dt_du = ttnn.add(ttnn.neg(ttnn.square(t)), 1.0)
        d_u_from_t = ttnn.multiply(d_norm_action, dt_du)
        two_t = ttnn.multiply(t, 2.0)
        d_mean = ttnn.multiply(ttnn.add(d_u_from_t, ttnn.multiply(d_log_prob, two_t)), self.mask)
        std_eps = ttnn.multiply(std, noise)
        d_log_std = ttnn.multiply(
            ttnn.add(ttnn.multiply(d_u_from_t, std_eps), ttnn.multiply(d_log_prob, ttnn.add(ttnn.multiply(two_t, std_eps), -1.0))),
            self.mask,
        )
        d_logstd_draw = ttnn.multiply(ttnn.add(ttnn.neg(ttnn.square(tanh_raw)), 1.0), self.log_std_half_span)
        d_raw = ttnn.multiply(d_log_std, d_logstd_draw)
        return ttnn.concat([d_mean, d_raw], dim=1)


class TTQMLPModel:
    """Device counterpart of upstream `QMLPModel`: `[normalized_obs_p | norm_action_p] -> TTMLP -> Q / logits`.

    Uses `TTLinear`'s `row_map` on the first layer so device concatenation `[obs_p | act_p]` stays tile-aligned while
    checkpoints and Adam moments map bit-for-bit to torch's contiguous `[obs_dim + action_dim]` weight layout.
    """

    def __init__(self, ctx: TTContext, mirror: Any) -> None:
        self.ctx, self.mirror = ctx, mirror
        self.obs_groups = list(mirror.obs_groups)
        self.obs_dim = int(mirror.obs_dim)
        self.obs_dim_p = pad_up(self.obs_dim)
        self.action_dim = int(mirror.action_dim)
        self.act_dim_p = pad_up(self.action_dim)
        self.normalizer = TTEmpiricalNormalization(ctx, mirror.obs_normalizer, self.obs_dim) if mirror.obs_normalization else None
        row_map = (list(range(self.obs_dim)) + [self.obs_dim_p + j for j in range(self.action_dim)], self.obs_dim_p + self.act_dim_p)
        self.mlp = TTMLP(ctx, mirror.mlp, first_row_map=row_map)
        self.output_dim = int(self.mlp.out_features)
        self.output_dim_p = pad_up(self.output_dim)

    def latent(self, obs_dev: Any) -> Any:
        return self.normalizer.forward(obs_dev) if self.normalizer is not None else obs_dev

    def _cat_in(self, obs_dev: Any, norm_action_dev: Any) -> Any:
        ttnn = self.ctx.ttnn
        x_obs = self.latent(obs_dev)
        if self.ctx.is_bf16:
            if x_obs.dtype != ttnn.bfloat16:
                x_obs = ttnn.typecast(x_obs, ttnn.bfloat16)
            if norm_action_dev.dtype != ttnn.bfloat16:
                norm_action_dev = ttnn.typecast(norm_action_dev, ttnn.bfloat16)
        return ttnn.concat([x_obs, norm_action_dev], dim=1)

    def forward(self, obs_dev: Any, norm_action_dev: Any) -> Any:
        return self.mlp.forward(self._cat_in(obs_dev, norm_action_dev))

    def forward_train(self, obs_dev: Any, norm_action_dev: Any) -> tuple[Any, list]:
        return self.mlp.forward_train(self._cat_in(obs_dev, norm_action_dev))

    def backward(self, cache: list, d_out: Any, *, input_grad: bool = False) -> Any:
        if not input_grad:
            return self.mlp.backward(cache, d_out, input_grad=False)
        grads, d_in = self.mlp.backward(cache, d_out, input_grad=True)
        d_act = d_in[:, self.obs_dim_p : self.obs_dim_p + self.act_dim_p]
        return grads, d_act

    def parameters(self) -> list:
        return self.mlp.parameters()

    def set_parameters(self, values: list) -> None:
        self.mlp.set_parameters(values)

    def update_normalization(self, obs_dev: Any, rows: int) -> None:
        if self.normalizer is not None:
            self.normalizer.update(obs_dev, rows)

    def set_training(self, training: bool) -> None:
        if self.normalizer is not None:
            self.normalizer.training = training

    def copy_normalizer_from(self, src: "TTQMLPModel") -> None:
        """Copy online critic's normalizer buffers into a target critic in place (trace-safe, T-15)."""
        if self.normalizer is None or src.normalizer is None:
            return
        ctx = self.ctx
        dst_n, src_n = self.normalizer, src.normalizer
        dst_n._mean = ctx.put(dst_n._mean, src_n._mean)
        dst_n._var = ctx.put(dst_n._var, src_n._var)
        dst_n._std = ctx.put(dst_n._std, src_n._std)
        dst_n._std_eps = ctx.put(dst_n._std_eps, src_n._std_eps)
        dst_n._inv_std_eps = ctx.put(dst_n._inv_std_eps, src_n._inv_std_eps)
        if ctx.is_bf16:
            dst_n._mean_bf16 = ctx.put(dst_n._mean_bf16, src_n._mean_bf16)
            dst_n._inv_std_eps_bf16 = ctx.put(dst_n._inv_std_eps_bf16, src_n._inv_std_eps_bf16)
        dst_n.count = src_n.count

    def sync_from_torch(self) -> None:
        if self.normalizer is not None:
            self.normalizer.sync_from_torch()
        self.mlp.sync_from_torch()

    def sync_to_torch(self) -> None:
        if self.normalizer is not None:
            self.normalizer.sync_to_torch()
        self.mlp.sync_to_torch()


class _TTActorModel:
    """Thin device wrapper for SAC's actor `MLPModel` + `TTSquashedGaussian`."""

    def __init__(self, ctx: TTContext, mirror: Any) -> None:
        self.ctx, self.mirror = ctx, mirror
        self.obs_groups = list(mirror.obs_groups)
        self.obs_dim = int(mirror.obs_dim)
        self.obs_dim_p = pad_up(self.obs_dim)
        self.normalizer = TTEmpiricalNormalization(ctx, mirror.obs_normalizer, self.obs_dim) if mirror.obs_normalization else None
        self.mlp = TTMLP(ctx, mirror.mlp)
        self.dist = TTSquashedGaussian(ctx, mirror.distribution)
        self.output_dim = self.dist.dim
        self.output_dim_p = self.dist.dim_p

    def latent(self, obs_dev: Any) -> Any:
        return self.normalizer.forward(obs_dev) if self.normalizer is not None else obs_dev

    def forward_sample(self, obs_dev: Any, noise: Any, *, need_logp: bool = True) -> dict[str, Any]:
        return self.dist.forward_sample(self.mlp.forward(self.latent(obs_dev)), noise, need_logp=need_logp)

    def forward_train_sample(self, obs_dev: Any, noise: Any) -> tuple[dict[str, Any], list]:
        mlp_out, mlp_cache = self.mlp.forward_train(self.latent(obs_dev))
        sample = self.dist.forward_sample(mlp_out, noise, need_logp=True)
        return sample, mlp_cache

    def backward(self, mlp_cache: list, dist_cache: tuple, d_norm_action: Any, d_log_prob: Any) -> list:
        d_out = self.dist.backward(dist_cache, d_norm_action, d_log_prob)
        return self.mlp.backward(mlp_cache, d_out)

    def parameters(self) -> list:
        return self.mlp.parameters()

    def set_parameters(self, values: list) -> None:
        self.mlp.set_parameters(values)

    def update_normalization(self, obs_dev: Any, rows: int) -> None:
        if self.normalizer is not None:
            self.normalizer.update(obs_dev, rows)

    def set_training(self, training: bool) -> None:
        if self.normalizer is not None:
            self.normalizer.training = training

    def sync_from_torch(self) -> None:
        if self.normalizer is not None:
            self.normalizer.sync_from_torch()
        self.mlp.sync_from_torch()

    def sync_to_torch(self) -> None:
        if self.normalizer is not None:
            self.normalizer.sync_to_torch()
        self.mlp.sync_to_torch()


# -- helper math on device ----------------------------------------------------------------------------------------------------------
def _stable_log_softmax(ctx: TTContext, logits: Any, mask_neg_inf: Any) -> tuple[Any, Any]:
    """Stable fp32 `(log_softmax, softmax)` with padded columns masked to `-1e9` (`rel_fro = 3.6e-8`)."""
    ttnn = ctx.ttnn
    cfg = ctx.compute_cfg_fp32
    xm = ttnn.add(logits, mask_neg_inf)
    mx = ttnn.max(xm, dim=-1, keepdim=True)
    shifted = ttnn.subtract(xm, mx)
    exp_s = ttnn.exp(shifted)
    lse = ttnn.log(ttnn.sum(exp_s, dim=-1, keepdim=True, compute_kernel_config=cfg))
    log_sm = ttnn.subtract(shifted, lse)
    probs = ttnn.exp(log_sm)
    return log_sm, probs


def _min_ensemble(ctx: TTContext, values: list) -> tuple[Any, list]:
    """Elementwise minimum over `values` (`[B, 1]` each) and exact `torch.stack(values).min(dim=0).values` backward weights (first-index tie breaking)."""
    ttnn = ctx.ttnn
    q_min = values[0]
    for v in values[1:]:
        q_min = ttnn.minimum(q_min, v)
    taken = ttnn.eq(values[0], q_min)
    weights = [taken]
    for v in values[1:]:
        sel = ttnn.multiply(ttnn.eq(v, q_min), ttnn.subtract(1.0, taken))
        weights.append(sel)
        taken = ttnn.add(taken, sel)
    return q_min, weights


def _select_first_argmin(ctx: TTContext, values: list, outputs: list) -> Any:
    """Select `outputs[argmin(values)]` per row with first-index tie breaking (matches `torch.stack(values).argmin(0)`)."""
    ttnn = ctx.ttnn
    q_min = values[0]
    for v in values[1:]:
        q_min = ttnn.minimum(q_min, v)
    taken = ttnn.eq(values[0], q_min)
    selected = ttnn.multiply(outputs[0], taken)
    for v, out in zip(values[1:], outputs[1:]):
        not_taken = ttnn.subtract(1.0, taken)
        sel = ttnn.multiply(ttnn.eq(v, q_min), not_taken)
        selected = ttnn.add(selected, ttnn.multiply(out, sel))
        taken = ttnn.add(taken, sel)
    return selected


# -- TTSAC algorithm ----------------------------------------------------------------------------------------------------------------
class TTSAC(TraceMixin, SAC):
    """SAC on Tenstorrent Blackhole, injected into the unmodified upstream `OffPolicyRunner`."""

    def __init__(self, actor, critics, storage, *, tt_cfg: dict | None = None, **kwargs) -> None:
        if kwargs.get("multi_gpu_cfg") is not None:
            raise NotImplementedError("TTSAC multi-chip data parallel is deferred to Host B; use mesh_shape=[1, 1]")
        if str(kwargs.get("optimizer", "adam")).lower() != "adam":
            raise NotImplementedError("TTSAC implements Adam only")
        if float(kwargs.get("weight_decay", 0.0)) != 0.0:
            raise NotImplementedError("TTSAC does not implement weight_decay != 0 yet")
        if kwargs.get("use_mixed_precision"):
            raise NotImplementedError("use tt_cfg['dtype'] = 'bfloat16' for mixed precision on TT")
        if kwargs.get("symmetry_cfg") is not None:
            raise NotImplementedError("TTSAC with symmetry_cfg is not implemented yet")
        if kwargs.get("use_cuda_graph"):
            raise NotImplementedError("use tt_cfg['trace'] = True for graph capture on TT")
        if any(getattr(m, "obs_groups_2d", None) for m in (actor, *critics)):
            raise NotImplementedError("TTSAC with CNN/image models (QCNNModel) is not implemented yet")
        super().__init__(actor, critics, storage, **kwargs)
        if self._actor_batch_norms or self._critic_batch_norms:
            raise NotImplementedError("TTSAC does not support BatchNorm / ResidualMLP networks yet; use standard MLP")

        tt_cfg = dict(tt_cfg or {})
        mesh_shape = tuple(tt_cfg.pop("mesh_shape", (1, 1)))
        if mesh_shape != (1, 1):
            raise NotImplementedError(f"TTSAC supports single-chip mesh_shape=(1, 1) only for now, got {mesh_shape}")
        self.trace_enabled = bool(tt_cfg.pop("trace", False))
        self.math_fidelity = str(tt_cfg.pop("math_fidelity", "HiFi4"))
        self.dtype = str(tt_cfg.pop("dtype", "float32"))
        self._mesh_kwargs = {k: tt_cfg.pop(k) for k in ("fabric_config", "trace_region_size", "l1_small_size") if k in tt_cfg}
        if tt_cfg:
            raise ValueError(f"unknown tt_cfg keys: {sorted(tt_cfg)}")
        if self.trace_enabled:
            self._mesh_kwargs.setdefault("trace_region_size", 192 * 1024 * 1024)

        self.tray = acquire_tray_mesh(mesh_shape, **self._mesh_kwargs)
        if _CAPTURED_TRACES.get(id(self.tray), 0):
            raise RuntimeError("a captured trace is alive on this mesh: construct every algorithm BEFORE the first trace is captured, or call release_traces() (TTNN_ISSUES T-15)")
        self.ctx = TTContext.create(self.tray.mesh_device, math_fidelity=self.math_fidelity, mesh_shape=self.tray.mesh_shape, dtype=self.dtype)
        if self.trace_enabled:
            self.tray.add_close_hook(self.release_traces)

        self.ctx.check_batch(storage.num_envs, "num_envs")
        self.ctx.check_batch(self.batch_size, "batch_size")

        # Device models (built from upstream mirrors for bit-identical initialization)
        self.tt_actor = _TTActorModel(self.ctx, self._raw_actor)
        self.tt_critics = [TTQMLPModel(self.ctx, m) for m in self._raw_critics]
        self.tt_target_critics = [TTQMLPModel(self.ctx, m) for m in self.target_critics]
        self.share_obs = self.tt_actor.obs_groups == self.tt_critics[0].obs_groups
        assert all(c.obs_groups == self.tt_critics[0].obs_groups for c in self.tt_critics), "all SAC critics must share obs_groups"
        self.num_critics = len(self.tt_critics)

        # Categorical C51 constants (preallocated before any trace capture: T-15)
        self.categorical = self.critic_loss_type == "categorical"
        if self.categorical:
            self.bins_p = pad_up(self.num_bins)
            bins_h = pad_vector(self._bin_values.detach().cpu(), self.bins_p, 0.0)
            self._bin_values_dev = self.ctx.upload(bins_h, op="H-6", batch_sharded=False)
            self._bin_mask = self.ctx.upload(mask_row(self.num_bins, self.bins_p), op="H-6", batch_sharded=False)
            neg_inf = torch.zeros(1, self.bins_p)
            neg_inf[0, self.num_bins :] = -1e9
            self._bin_neg_inf = self.ctx.upload(neg_inf, op="H-6", batch_sharded=False)
            self._proj_zeros_rm = self.ctx.upload_rm_into(None, torch.zeros(self.batch_size, self.bins_p), op="H-6", batch_sharded=False)
        else:
            self._col0 = self.ctx.upload(unit_row(0, TILE), op="H-6", batch_sharded=False)

        # Learnable temperature log_alpha & 3 device Adam optimizers (persistent before any trace capture)
        self.log_alpha_dev = self.ctx.upload_scalar(float(self.log_alpha.detach().item()), op="H-6")
        self.actor_adam = TTAdam(self.ctx, self.tt_actor.parameters())
        self.critic_adam = TTAdam(self.ctx, self._critic_params())
        self.alpha_adam = TTAdam(self.ctx, [self.log_alpha_dev])
        self._lr_actor = self.ctx.upload_scalar(self._base_learning_rates[0], op="H-8")
        self._lr_critic = self.ctx.upload_scalar(self._base_learning_rates[1], op="H-8")
        self._lr_alpha = self.ctx.upload_scalar(self._base_learning_rates[2], op="H-8")

        # Persistent trace buffers & loss accumulators (T-15: all allocated before first capture)
        self._traces: dict[str, int] = {}
        self._buf: dict[str, Any] = {}
        for name in ("actor", "alpha", "entropy", "critic", "q_value"):
            self._buf["acc." + name] = self.ctx.upload_scalar(0.0, op="H-8")
        self._buf["act.std_mean"] = self.ctx.upload_scalar(float(self._raw_actor.distribution.std.mean().item()), op="H-6")
        self._preallocate_buffers()

        # Reusable host staging arrays
        self._act_obs_buf: torch.Tensor | None = None
        self._act_noise_buf: torch.Tensor | None = None
        self._step_host: dict[str, torch.Tensor] = {}
        self.timer = SectionTimer(self.ctx, enabled=False)
        self._actor_stale = False
        self._critic_stale = False
        self._optimizer_stale = False
        self._std_host = self._raw_actor.distribution.std.detach().clone()

    def _preallocate_buffers(self) -> None:
        """Allocate all fixed-shape trace input/output buffers BEFORE any capture (T-15)."""
        ctx = self.ctx
        n_env = self.storage.num_envs
        B = self.batch_size
        oa, oc, A = self.tt_actor.obs_dim_p, self.tt_critics[0].obs_dim_p, self.tt_actor.output_dim_p
        rm = lambda r, c: ctx.upload_rm_into(None, torch.zeros(r, c, dtype=torch.float32), op="H-6", batch_sharded=True)
        # act buffers
        self._buf["act.obs_rm"] = rm(n_env, oa)
        self._buf["act.noise_rm"] = rm(n_env, A)
        self._buf["act.action_rm"] = ctx.upload_rm_into(None, torch.zeros(n_env, self.tt_actor.output_dim, dtype=torch.float32), op="H-6", batch_sharded=True)
        # update step buffers
        self._buf["upd.obs_a_rm"] = rm(B, oa)
        self._buf["upd.next_obs_a_rm"] = rm(B, oa)
        if not self.share_obs:
            self._buf["upd.obs_c_rm"] = rm(B, oc)
            self._buf["upd.next_obs_c_rm"] = rm(B, oc)
        self._buf["upd.norm_act_rm"] = rm(B, A)
        self._buf["upd.scalars_rm"] = rm(B, TILE)  # col 0 = reward, col 1 = bootstrap_discount
        self._buf["upd.actor_noise_rm"] = rm(B, A)
        self._buf["upd.next_noise_rm"] = rm(B, A)

    # -- parameter helpers & mirror sync --------------------------------------------------------------------------------------------
    def _critic_params(self) -> list:
        return [p for c in self.tt_critics for p in c.parameters()]

    def _set_critic_params(self, values: list) -> None:
        off = 0
        for c in self.tt_critics:
            n = len(c.parameters())
            c.set_parameters(values[off : off + n])
            off += n

    def _polyak_update_targets(self) -> None:
        """In-place Polyak averaging `target = (1 - tau) * target + tau * online` and obs-normalizer copy on device."""
        ttnn = self.ctx.ttnn
        U, UT = ttnn.UnaryWithParam, ttnn.UnaryOpType
        a_act = [U(UT.MUL_UNARY_SFPU, 1.0 - self.tau)]
        b_act = [U(UT.MUL_UNARY_SFPU, self.tau)]
        for tgt, src in zip(self.tt_target_critics, self.tt_critics):
            for pt, ps in zip(tgt.parameters(), src.parameters()):
                ttnn.add(pt, ps, input_tensor_a_activations=a_act, input_tensor_b_activations=b_act, output_tensor=pt)
            for layer in tgt.mlp.layers:
                layer.refresh_bf16()
            tgt.copy_normalizer_from(src)

    def _mlp_param_slots(self, mirror_model: Any, tt_mlp: TTMLP, base: int) -> dict[int, tuple]:
        lin_idx = [i for i, m in enumerate(mirror_model.mlp) if type(m).__name__ == "Linear"]
        slots = {}
        for k, mod_i in enumerate(lin_idx):
            lin = mirror_model.mlp[mod_i]
            slots[id(lin.weight)] = (lin.weight, base + 2 * k, "weight", tt_mlp.layers[k])
            slots[id(lin.bias)] = (lin.bias, base + 2 * k + 1, "bias", tt_mlp.layers[k])
        return slots

    def _sync_adam_from_torch(self, torch_opt: Any, tt_adam: TTAdam, slots: list[tuple]) -> None:
        ctx = self.ctx
        state = torch_opt.state
        m = [ctx.ttnn.zeros_like(t) for t in tt_adam.m]
        v = [ctx.ttnn.zeros_like(t) for t in tt_adam.v]
        step = 0
        for p, idx, kind, owner in slots:
            if p not in state or "exp_avg" not in state[p]:
                continue
            step = max(step, int(state[p]["step"]))
            for store, key in ((m, "exp_avg"), (v, "exp_avg_sq")):
                t = state[p][key]
                if kind == "weight":
                    store[idx] = ctx.upload(owner.weight_to_host(t), op="H-6", batch_sharded=False)
                elif kind == "bias":
                    store[idx] = ctx.upload(owner.bias_to_host(t), op="H-6", batch_sharded=False)
                else:
                    store[idx] = ctx.upload_scalar(float(t.item()), op="H-6")
        tt_adam.load_state(m, v, step)

    def _sync_adam_to_torch(self, torch_opt: Any, tt_adam: TTAdam, slots: list[tuple]) -> None:
        if tt_adam.t == 0:
            return
        ctx = self.ctx
        for p, idx, kind, owner in slots:
            host = []
            for tensor in (tt_adam.m[idx], tt_adam.v[idx]):
                t = ctx.download(tensor, op="H-6", batch_sharded=False)
                if kind == "weight":
                    host.append(owner.weight_from_host(t))
                elif kind == "bias":
                    host.append(owner.bias_from_host(t))
                else:
                    host.append(torch.tensor(float(t[0, 0]), dtype=torch.float32))
            torch_opt.state[p] = {"step": torch.tensor(float(tt_adam.t)), "exp_avg": host[0].clone(), "exp_avg_sq": host[1].clone()}

    def _actor_slots(self) -> list[tuple]:
        s = self._mlp_param_slots(self._raw_actor, self.tt_actor.mlp, 0)
        return [s[id(p)] for p in self.actor_optimizer.param_groups[0]["params"] if id(p) in s]

    def _critic_slots(self) -> list[tuple]:
        s, base = {}, 0
        for mirror, tt_c in zip(self._raw_critics, self.tt_critics):
            s.update(self._mlp_param_slots(mirror, tt_c.mlp, base))
            base += len(tt_c.parameters())
        return [s[id(p)] for p in self.critic_optimizer.param_groups[0]["params"] if id(p) in s]

    def _alpha_slots(self) -> list[tuple]:
        return [(self.log_alpha, 0, "scalar", None)]

    def sync_to_torch(self, optimizer: bool = False, actor_only: bool = False) -> None:
        if self._actor_stale:
            self.tt_actor.sync_to_torch()
            self._actor_stale = False
        if not actor_only and self._critic_stale:
            for c in self.tt_critics:
                c.sync_to_torch()
            for tc in self.tt_target_critics:
                tc.sync_to_torch()
            val = float(self.ctx.download(self.log_alpha_dev, op="H-6", batch_sharded=False)[0, 0])
            with torch.no_grad():
                self.log_alpha.fill_(val)
            self._critic_stale = False
        if optimizer and self._optimizer_stale:
            self._sync_adam_to_torch(self.actor_optimizer, self.actor_adam, self._actor_slots())
            self._sync_adam_to_torch(self.critic_optimizer, self.critic_adam, self._critic_slots())
            self._sync_adam_to_torch(self.alpha_optimizer, self.alpha_adam, self._alpha_slots())
            self._optimizer_stale = False

    def sync_from_torch(self) -> None:
        self.tt_actor.sync_from_torch()
        for c in self.tt_critics:
            c.sync_from_torch()
        for tc in self.tt_target_critics:
            tc.sync_from_torch()
        self.ctx.upload_scalar_into(self.log_alpha_dev, float(self.log_alpha.detach().item()), op="H-6")
        self._sync_adam_from_torch(self.actor_optimizer, self.actor_adam, self._actor_slots())
        self._sync_adam_from_torch(self.critic_optimizer, self.critic_adam, self._critic_slots())
        self._sync_adam_from_torch(self.alpha_optimizer, self.alpha_adam, self._alpha_slots())
        self._actor_stale = self._critic_stale = self._optimizer_stale = False

    def get_policy(self):
        return LazyPolicyProxy(lambda: self.sync_to_torch(actor_only=True), self._raw_actor)

    def save(self) -> dict:
        self.sync_to_torch(optimizer=True)
        return super().save()

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.sync_to_torch(optimizer=True)
        ok = super().load(loaded_dict, load_cfg, strict)
        self.sync_from_torch()
        return ok

    def train_mode(self) -> None:
        super().train_mode()
        self.tt_actor.set_training(True)
        for c in self.tt_critics:
            c.set_training(True)
        for tc in self.tt_target_critics:
            tc.set_training(False)

    def eval_mode(self) -> None:
        super().eval_mode()
        self.tt_actor.set_training(False)
        for c in self.tt_critics:
            c.set_training(False)
        for tc in self.tt_target_critics:
            tc.set_training(False)

    # -- rollout acting -------------------------------------------------------------------------------------------------------------
    def _act_graph(self) -> None:
        ttnn = self.ctx.ttnn
        obs_t = ttnn.to_layout(self._buf["act.obs_rm"], ttnn.TILE_LAYOUT)
        noise_t = ttnn.to_layout(self._buf["act.noise_rm"], ttnn.TILE_LAYOUT)
        res = self.tt_actor.forward_sample(obs_t, noise_t, need_logp=False)
        act_rm = ttnn.to_layout(res["action"], ttnn.ROW_MAJOR_LAYOUT)[:, : self.tt_actor.output_dim]
        self.ctx.put(self._buf["act.action_rm"], act_rm)
        std_mean = ttnn.multiply(
            ttnn.sum(ttnn.mean(res["std"], dim=0, keepdim=True, compute_kernel_config=self.ctx.compute_cfg_fp32), dim=-1, keepdim=True, compute_kernel_config=self.ctx.compute_cfg_fp32),
            1.0 / self.tt_actor.output_dim,
        )
        self.ctx.put(self._buf["act.std_mean"], std_mean)

    @torch.no_grad()
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions on device (uniform during warm-up, held or Gaussian exploration afterwards)."""
        uniform = not self._actor_loaded and self.num_env_steps * self.storage.num_envs < self.num_warmup_transitions
        n = obs.batch_size[0]
        A = self.tt_actor.output_dim
        # Draw noise matching upstream's exact exploration stream (upstream `_act` always draws actor noise first)
        if uniform:
            noise_raw = torch.randn(n, A)
        elif self.exploration_type == "held":
            _ = torch.randn(n, A)
            resample = self._noise_steps_left <= 0
            self._noise.copy_(torch.where(resample[:, None], torch.randn_like(self._noise), self._noise))
            repeats = torch.searchsorted(self._noise_repeat_cdf, torch.rand_like(self._noise_steps_left.float()))
            self._noise_steps_left.copy_(torch.where(resample, repeats + 1, self._noise_steps_left) - 1)
            noise_raw = self._noise
        else:
            noise_raw = torch.randn(n, A)

        self._act_obs_buf = stage_obs(obs, self.tt_actor.obs_groups, self.tt_actor.obs_dim_p, out=self._act_obs_buf)
        self.ctx.host_ops.count("H-3", self._act_obs_buf.numel() * 4)
        self._act_noise_buf = pad_matrix(noise_raw, n, self.tt_actor.output_dim_p, out=self._act_noise_buf)
        with self.timer.section("act.upload"):
            self.ctx.upload_rm_into(self._buf["act.obs_rm"], self._act_obs_buf, op="H-1", batch_sharded=True)
            self.ctx.upload_rm_into(self._buf["act.noise_rm"], self._act_noise_buf, op="H-4", batch_sharded=True)
        with self.timer.section("act.compute"):
            if self.trace_enabled and "act" in self._traces:
                self._replay("act")
            else:
                self._act_graph()
                if self.trace_enabled:
                    self._capture("act", self._act_graph)
        with self.timer.section("act.download"):
            actions = self.ctx.download(self._buf["act.action_rm"], op="H-2").contiguous()
        if uniform:
            dist = self._raw_actor.distribution
            u_act = torch.rand(n, A) * 2.0 - 1.0
            actions = (dist.range_offset + dist.range_scale * u_act).to(torch.float32)  # type: ignore
        self.transition.observations = obs
        self.transition.actions = actions
        return actions

    @torch.no_grad()
    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> dict[str, torch.Tensor]:
        """Store transition in host ReplayBuffer (H-11) and track reward-normalization statistics."""
        self.ctx.host_ops.count("H-11", int(rewards.numel() * 4))
        return super().process_env_step(obs, rewards, dones, extras)

    # -- on-device C51 categorical projection & expected Q --------------------------------------------------------------------------
    def _expected_q_and_probs(self, out: Any) -> tuple[Any, Any, Any]:
        """Returns `(q_val [B, 1], log_sm [B, Kp] or None, probs [B, Kp] or None)`."""
        if not self.categorical:
            return out[:, 0:1], None, None
        ttnn = self.ctx.ttnn
        log_sm, probs = _stable_log_softmax(self.ctx, out, self._bin_neg_inf)
        q_val = ttnn.sum(ttnn.multiply(probs, self._bin_values_dev), dim=-1, keepdim=True, compute_kernel_config=self.ctx.compute_cfg_fp32)
        return q_val, log_sm, probs

    def _project_categorical(self, probs: Any, rewards: Any, discounts: Any, entropy_bonus: Any) -> Any:
        """Exact on-device C51 projection onto `num_bins` fixed support via `ttnn.scatter_add` (`rel_fro = 0.00e+00`)."""
        ttnn = self.ctx.ttnn
        v_min, v_max = self.value_range
        inv_delta = (self.num_bins - 1) / (v_max - v_min)
        k_max = float(self.num_bins - 1)
        # shifted = rewards + discounts * (bin_values - entropy_bonus)  -> [B, bins_p]
        shifted = ttnn.add(rewards, ttnn.multiply(discounts, ttnn.subtract(self._bin_values_dev, entropy_bonus)))
        pos = ttnn.multiply(ttnn.subtract(ttnn.clamp(shifted, min=v_min, max=v_max), v_min), inv_delta)
        lo_f = ttnn.clamp(ttnn.floor(pos), min=0.0, max=k_max)
        hi_f = ttnn.minimum(ttnn.add(lo_f, 1.0), k_max)
        uw = ttnn.subtract(pos, lo_f)
        # Padded bin columns get index 0 and source probability 0.0 so they never affect bin 0
        lo_i = ttnn.typecast(ttnn.to_layout(ttnn.multiply(lo_f, self._bin_mask), ttnn.ROW_MAJOR_LAYOUT), ttnn.int32)
        hi_i = ttnn.typecast(ttnn.to_layout(ttnn.multiply(hi_f, self._bin_mask), ttnn.ROW_MAJOR_LAYOUT), ttnn.int32)
        p_real = ttnn.multiply(probs, self._bin_mask)
        s1 = ttnn.to_layout(ttnn.multiply(p_real, ttnn.subtract(1.0, uw)), ttnn.ROW_MAJOR_LAYOUT)
        s2 = ttnn.to_layout(ttnn.multiply(p_real, uw), ttnn.ROW_MAJOR_LAYOUT)
        tgt_rm = ttnn.scatter_add(ttnn.scatter_add(self._proj_zeros_rm, 1, lo_i, s1), 1, hi_i, s2)
        return ttnn.to_layout(tgt_rm, ttnn.TILE_LAYOUT)

    # -- on-device fixed-shape gradient step (traceable) ----------------------------------------------------------------------------
    def _step_graph(self, update_actor: bool) -> None:
        """One fixed-shape SAC gradient step (actor+alpha if `update_actor`, then critics+Polyak target update) on device."""
        ctx = self.ctx
        ttnn = ctx.ttnn
        cfg = ctx.compute_cfg_fp32
        B = self.batch_size
        inv_B = 1.0 / B

        obs_a = ttnn.to_layout(self._buf["upd.obs_a_rm"], ttnn.TILE_LAYOUT)
        next_obs_a = ttnn.to_layout(self._buf["upd.next_obs_a_rm"], ttnn.TILE_LAYOUT)
        obs_c = obs_a if self.share_obs else ttnn.to_layout(self._buf["upd.obs_c_rm"], ttnn.TILE_LAYOUT)
        next_obs_c = next_obs_a if self.share_obs else ttnn.to_layout(self._buf["upd.next_obs_c_rm"], ttnn.TILE_LAYOUT)
        norm_act = ttnn.to_layout(self._buf["upd.norm_act_rm"], ttnn.TILE_LAYOUT)
        scalars = ttnn.to_layout(self._buf["upd.scalars_rm"], ttnn.TILE_LAYOUT)
        rewards = scalars[:, 0:1]
        discounts = scalars[:, 1:2]

        alpha_val = ttnn.exp(self.log_alpha_dev)  # [1, 1], detached for actor & critic losses

        # 1. Actor and entropy temperature update (upstream order: BEFORE critics)
        if update_actor:
            actor_noise = ttnn.to_layout(self._buf["upd.actor_noise_rm"], ttnn.TILE_LAYOUT)
            sample, actor_cache = self.tt_actor.forward_train_sample(obs_a, actor_noise)
            pol_act = sample["norm_action"]
            logp = sample["log_prob"]  # [B, 1]

            # Evaluate online critics on policy actions (frozen weights, need dQ/d(pol_act))
            q_vals, q_probs, q_caches = [], [], []
            for critic in self.tt_critics:
                out_c, c_cache = critic.forward_train(obs_c, pol_act)
                qv, _, pr = self._expected_q_and_probs(out_c)
                q_vals.append(qv)
                q_probs.append(pr)
                q_caches.append(c_cache)
            q_min, q_weights = _min_ensemble(ctx, q_vals)
            # actor_loss = mean(alpha * log_prob - q_min)
            actor_loss = ttnn.mean(ttnn.subtract(ttnn.multiply(logp, alpha_val), q_min), dim=0, keepdim=True, compute_kernel_config=cfg)

            # Backprop -q_min / B through critics to get d(-q_min/B) / d(pol_act)
            d_pol_act = None
            for critic, qv, pr, c_cache, wk in zip(self.tt_critics, q_vals, q_probs, q_caches, q_weights):
                d_q = ttnn.multiply(wk, -inv_B)  # [B, 1]
                if self.categorical:
                    # d E_p[z] / d logits = p * (z - E_p[z])
                    d_logits = ttnn.multiply(d_q, ttnn.multiply(pr, ttnn.subtract(self._bin_values_dev, qv)))
                    d_logits = ttnn.multiply(d_logits, self._bin_mask)
                else:
                    d_logits = ttnn.multiply(d_q, self._col0)
                _, d_act_k = critic.backward(c_cache, d_logits, input_grad=True)
                d_pol_act = d_act_k if d_pol_act is None else ttnn.add(d_pol_act, d_act_k)

            # Backprop through SquashedGaussian + Actor MLP
            d_logp = ttnn.multiply(alpha_val, inv_B)
            actor_mlp_grads = self.tt_actor.backward(actor_cache, sample["cache"], d_pol_act, d_logp)
            actor_grads = [g for pair in actor_mlp_grads for g in pair]
            if self.max_grad_norm is not None:
                actor_grads, _ = clip_grad_norm(ctx, actor_grads, self.max_grad_norm)
            self.tt_actor.set_parameters(self.actor_adam.step(self.tt_actor.parameters(), actor_grads, self._lr_actor))

            # Entropy temperature alpha update: alpha_loss = exp(log_alpha) * (entropy - target_entropy)
            entropy = ttnn.neg(ttnn.mean(logp, dim=0, keepdim=True, compute_kernel_config=cfg))
            diff_ent = ttnn.subtract(entropy, float(self.target_entropy))
            alpha_loss = ttnn.multiply(alpha_val, diff_ent)
            d_log_alpha = alpha_loss  # d/d(log_alpha) [exp(log_alpha) * const] == exp(log_alpha) * const
            self.alpha_adam.step([self.log_alpha_dev], [d_log_alpha], self._lr_alpha)

            # Accumulate actor/alpha/entropy logs in place
            ctx.put(self._buf["acc.actor"], ttnn.add(self._buf["acc.actor"], actor_loss))
            ctx.put(self._buf["acc.alpha"], ttnn.add(self._buf["acc.alpha"], alpha_loss))
            ctx.put(self._buf["acc.entropy"], ttnn.add(self._buf["acc.entropy"], entropy))

        # 2. Critic update (uses updated actor & alpha, matching upstream `_gradient_step`!)
        alpha_crit = ttnn.exp(self.log_alpha_dev)
        next_noise = ttnn.to_layout(self._buf["upd.next_noise_rm"], ttnn.TILE_LAYOUT)
        next_sample = self.tt_actor.forward_sample(next_obs_a, next_noise, need_logp=True)
        next_act = next_sample["norm_action"]
        ent_bonus = ttnn.multiply(next_sample["log_prob"], alpha_crit)  # alpha * next_log_prob

        next_outs, next_qvals, next_probs = [], [], []
        for tc in self.tt_target_critics:
            out_t = tc.forward(next_obs_c, next_act)
            qv, _, pr = self._expected_q_and_probs(out_t)
            next_outs.append(out_t)
            next_qvals.append(qv)
            next_probs.append(pr)

        if self.categorical:
            sel_probs = _select_first_argmin(ctx, next_qvals, next_probs)
            target = self._project_categorical(sel_probs, rewards, discounts, ent_bonus)
        else:
            sel_q = next_qvals[0]
            for v in next_qvals[1:]:
                sel_q = ttnn.minimum(sel_q, v)
            target = ttnn.add(rewards, ttnn.multiply(discounts, ttnn.subtract(sel_q, ent_bonus)))

        # Online critics forward, loss, backward
        inv_N = 1.0 / self.num_critics
        total_c_loss = None
        total_q_mean = None
        critic_grads: list = []
        for critic in self.tt_critics:
            out_c, c_cache = critic.forward_train(obs_c, norm_act)
            qv, log_sm, pr = self._expected_q_and_probs(out_c)
            qm = ttnn.mean(qv, dim=0, keepdim=True, compute_kernel_config=cfg)
            total_q_mean = qm if total_q_mean is None else ttnn.add(total_q_mean, qm)
            if self.categorical:
                # Cross-entropy: -mean(sum(target * log_softmax(logits), dim=-1))
                ce_row = ttnn.neg(ttnn.sum(ttnn.multiply(target, log_sm), dim=-1, keepdim=True, compute_kernel_config=cfg))
                loss_k = ttnn.mean(ce_row, dim=0, keepdim=True, compute_kernel_config=cfg)
                # d(mean_k loss_k)/d(logits_k) = (probs_k - target) * mask / (N * B)
                d_out = ttnn.multiply(ttnn.multiply(ttnn.subtract(pr, target), self._bin_mask), inv_N * inv_B)
            else:
                err = ttnn.subtract(qv, target)
                loss_k = ttnn.mean(ttnn.square(err), dim=0, keepdim=True, compute_kernel_config=cfg)
                d_out = ttnn.multiply(ttnn.multiply(err, 2.0 * inv_N * inv_B), self._col0)
            total_c_loss = loss_k if total_c_loss is None else ttnn.add(total_c_loss, loss_k)
            c_mlp_grads = critic.backward(c_cache, d_out, input_grad=False)
            critic_grads += [g for pair in c_mlp_grads for g in pair]

        critic_loss = ttnn.multiply(total_c_loss, inv_N)
        q_mean = ttnn.multiply(total_q_mean, inv_N)
        if self.max_grad_norm is not None:
            critic_grads, _ = clip_grad_norm(ctx, critic_grads, self.max_grad_norm)
        self._set_critic_params(self.critic_adam.step(self._critic_params(), critic_grads, self._lr_critic))

        # 3. Polyak target update
        self._polyak_update_targets()

        ctx.put(self._buf["acc.critic"], ttnn.add(self._buf["acc.critic"], critic_loss))
        ctx.put(self._buf["acc.q_value"], ttnn.add(self._buf["acc.q_value"], q_mean))

    def _stage_and_upload_batch(self, batch: Any, update_actor: bool) -> None:
        """Stage one sampled ReplayBuffer batch on host (H-11/H-3) and upload ROW_MAJOR into persistent device buffers (H-1/H-4)."""
        ctx = self.ctx
        B = self.batch_size
        oa, oc, A = self.tt_actor.obs_dim_p, self.tt_critics[0].obs_dim_p, self.tt_actor.output_dim_p
        st = self._step_host
        st["obs_a"] = stage_obs(batch.observations, self.tt_actor.obs_groups, oa, out=st.get("obs_a"))
        st["next_obs_a"] = stage_obs(batch.next_observations, self.tt_actor.obs_groups, oa, out=st.get("next_obs_a"))
        ctx.upload_rm_into(self._buf["upd.obs_a_rm"], st["obs_a"], op="H-11", batch_sharded=True)
        ctx.upload_rm_into(self._buf["upd.next_obs_a_rm"], st["next_obs_a"], op="H-11", batch_sharded=True)
        if not self.share_obs:
            st["obs_c"] = stage_obs(batch.observations, self.tt_critics[0].obs_groups, oc, out=st.get("obs_c"))
            st["next_obs_c"] = stage_obs(batch.next_observations, self.tt_critics[0].obs_groups, oc, out=st.get("next_obs_c"))
            ctx.upload_rm_into(self._buf["upd.obs_c_rm"], st["obs_c"], op="H-11", batch_sharded=True)
            ctx.upload_rm_into(self._buf["upd.next_obs_c_rm"], st["next_obs_c"], op="H-11", batch_sharded=True)
        norm_act_h = self._normalize_actions(batch.actions)
        st["norm_act"] = pad_matrix(norm_act_h, B, A, out=st.get("norm_act"))
        ctx.upload_rm_into(self._buf["upd.norm_act_rm"], st["norm_act"], op="H-11", batch_sharded=True)
        sc = st.get("scalars")
        if sc is None or tuple(sc.shape) != (B, TILE) or sc.is_inference():
            with torch.inference_mode(False):
                sc = torch.zeros(B, TILE, dtype=torch.float32)
            st["scalars"] = sc
        with torch.no_grad():
            sc[:, 0] = batch.rewards.to(torch.float32).reshape(B)
            sc[:, 1] = batch.bootstrap_discounts.to(torch.float32).reshape(B)
        ctx.upload_rm_into(self._buf["upd.scalars_rm"], sc, op="H-11", batch_sharded=True)

        # Draw noise in EXACT upstream order: actor sample first (if updating actor), then next_action sample
        if update_actor:
            actor_noise = torch.randn(B, self.tt_actor.output_dim)
            st["actor_noise"] = pad_matrix(actor_noise, B, A, out=st.get("actor_noise"))
            ctx.upload_rm_into(self._buf["upd.actor_noise_rm"], st["actor_noise"], op="H-4", batch_sharded=True)
        next_noise = torch.randn(B, self.tt_actor.output_dim)
        st["next_noise"] = pad_matrix(next_noise, B, A, out=st.get("next_noise"))
        ctx.upload_rm_into(self._buf["upd.next_noise_rm"], st["next_noise"], op="H-4", batch_sharded=True)

    def _update_obs_normalizers(self) -> None:
        """Update device observation normalizers on newly collected transitions and copy to target critics."""
        if not self._num_steps_since_update:
            return
        observations = self.storage.latest_observations(self._num_steps_since_update)
        rows = observations.batch_size[0]
        if self.tt_actor.normalizer is not None:
            buf_a = stage_obs(observations, self.tt_actor.obs_groups, self.tt_actor.obs_dim_p)
            obs_a_dev = self.ctx.upload(buf_a, op="H-11", batch_sharded=True)
            self.tt_actor.update_normalization(obs_a_dev, rows)
        if any(c.normalizer is not None for c in self.tt_critics):
            if self.share_obs and self.tt_actor.normalizer is not None:
                obs_c_dev = obs_a_dev
            else:
                buf_c = stage_obs(observations, self.tt_critics[0].obs_groups, self.tt_critics[0].obs_dim_p)
                obs_c_dev = self.ctx.upload(buf_c, op="H-11", batch_sharded=True)
            for c in self.tt_critics:
                c.update_normalization(obs_c_dev, rows)
        if self.reward_normalization:
            returns = self._return_history[self.storage.latest_indices(self._num_steps_since_update)]  # type: ignore
            self._return_normalizer.update(returns.reshape(-1, 1))
        self._num_steps_since_update = 0

    def _model_stats_host(self) -> dict[str, float]:
        log_alpha_val = float(self.ctx.download(self.log_alpha_dev, op="H-5", batch_sharded=False)[0, 0])
        std_val = float(self.ctx.download(self._buf["act.std_mean"], op="H-5", batch_sharded=False)[0, 0])
        return {"Model/alpha": math.exp(log_alpha_val), "Model/mean_policy_std": std_val}

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Run `num_updates` fixed-shape SAC gradient steps on device and return `(losses, stats)`."""
        ctx = self.ctx
        ttnn = ctx.ttnn
        self._update_obs_normalizers()

        if self.storage.size < self.num_warmup_transitions or self.storage.size == 0:
            return {}, self._get_learning_rate_stats() | self._model_stats_host()

        for name in ("actor", "alpha", "entropy", "critic", "q_value"):
            ctx.put(self._buf["acc." + name], ttnn.multiply(self._buf["acc." + name], 0.0))

        phase = self.num_critic_updates % self.actor_update_interval
        actor_updates = 0
        for i in range(self.num_updates):
            factor = float(self._learning_rate_factor(self.num_critic_updates + i))
            ctx.upload_scalar_into(self._lr_actor, self._base_learning_rates[0] * factor, op="H-8")
            ctx.upload_scalar_into(self._lr_critic, self._base_learning_rates[1] * factor, op="H-8")
            ctx.upload_scalar_into(self._lr_alpha, self._base_learning_rates[2] * factor, op="H-8")

            batch = self._sample_batch()
            if self.reward_normalization:
                denom = torch.maximum(
                    self._return_normalizer._std.squeeze() + 1e-8,  # type: ignore
                    self._max_abs_return / self.reward_normalization_max_return,
                )
                batch.rewards = batch.rewards / denom

            update_actor = (phase + i) % self.actor_update_interval == 0
            self._stage_and_upload_batch(batch, update_actor)
            if update_actor:
                self.actor_adam.prepare_step()
                self.alpha_adam.prepare_step()
                actor_updates += 1
            self.critic_adam.prepare_step()

            key = "step_both" if update_actor else "step_critic"
            if self.trace_enabled and key in self._traces:
                with self.timer.section(f"update.{key}.replay"):
                    self._replay(key)
            else:
                self._step_graph(update_actor)
                if self.trace_enabled:
                    self._capture(key, lambda ua=update_actor: self._step_graph(ua))

        for c, tc in zip(self.tt_critics, self.tt_target_critics):
            if c.normalizer is not None and tc.normalizer is not None:
                tc.normalizer.count = c.normalizer.count
        if self.learning_rate_schedule != "constant":
            last_factor = float(self._learning_rate_factor(self.num_critic_updates + self.num_updates - 1))
            for opt, base_lr in zip((self.actor_optimizer, self.critic_optimizer, self.alpha_optimizer), self._base_learning_rates):
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * last_factor
        self.num_critic_updates += self.num_updates
        self.learning_rate = float(self._base_learning_rates[1] * self._learning_rate_factor(self.num_critic_updates))
        self._actor_stale = self._critic_stale = self._optimizer_stale = True

        dl = lambda k: float(ctx.download(self._buf["acc." + k], op="H-5", batch_sharded=False)[0, 0])
        losses: dict[str, float] = {"critic": dl("critic") / self.num_updates}
        stats: dict[str, float] = {
            **self._get_learning_rate_stats(),
            **self._model_stats_host(),
            "Model/mean_critic_q_value": dl("q_value") / self.num_updates,
        }
        if actor_updates > 0:
            losses["actor"] = dl("actor") / actor_updates
            losses["alpha"] = dl("alpha") / actor_updates
            stats["Model/mean_policy_entropy"] = dl("entropy") / actor_updates
        return losses, stats
