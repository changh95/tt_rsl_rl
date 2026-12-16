# SPDX-License-Identifier: BSD-3-Clause
"""TTNN counterparts of upstream `MLPModel`, `EmpiricalNormalization` and `GaussianDistribution` (BRIEF Phase 2, ADR-0001 option A).

Each TT module is built from the matching UPSTREAM torch module (its "mirror"): the mirror is the source of the initial weights (so the
initialisation is bit-identical to upstream for the same torch seed) and the sink of `sync_to_torch()` (used by `get_policy()`, `save()`
and the export paths, allow-list H-6). The device copy is the working copy. This file imports no torch and contains no torch compute: tensors only cross
through `TTContext.upload/download` and the padding helpers of `tt_common` (a test enforces that `ttnn.from_torch`/`to_torch` appear
nowhere else).

Numerics follow the measured noise floors of docs/porting/TOLERANCES.md: fp32 everywhere, HiFi4 + fp32 accumulation for matmul, the
accurate (non-approximate) mode for elementwise ops, `mean` of squared deviations (two-pass) instead of `ttnn.var`.
"""

from __future__ import annotations

import math
from typing import Any

from rsl_rl_tt.cnn import TTCNN, TTCNNStack
from rsl_rl_tt.rnn import TTRNN
from rsl_rl_tt.tt_common import TTContext, linear_from_host, linear_to_host, mask_row, pad_heads, pad_up, pad_vector, place_rows, stage_obs, stage_obs_mixed, take_rows, unpad_heads

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
ACTIVATIONS = ("elu", "relu", "tanh", "identity")  # v1 scope: what was measured in Phase 0 (BRIEF 1: everything else needs approval)


def _acc(ttnn: Any) -> dict:
    """Extra kwargs for fp32 binary ops: none. `fast_and_approximate_mode=False` is rejected for FLOAT32 outputs ("only supported for a
    BFLOAT16 output", TT_FATAL, 0.81.1: the flag only controls bf16 rounding) and the default path is the full-fp32 one; the measured
    errors (tests/tt/test_tt_modules.py, TOLERANCES.md) are what is relied on, not the flag. Kept as a single switch point."""
    return {}


class TTEmpiricalNormalization:
    """`(x - mean) / (std + eps)` with Welford-style running statistics, per feature, over the whole batch (upstream semantics)."""

    def __init__(self, ctx: TTContext, mirror: Any, dim: int) -> None:
        self.ctx, self.mirror, self.dim = ctx, mirror, dim
        self.dim_p = pad_up(dim)
        self.eps = float(mirror.eps)
        self.until = mirror.until
        self.count = 0  # host bookkeeping of the sample count (a Python int, exactly like upstream's long); never a tensor op
        self.training = True
        self._rate = ctx.upload_scalar(1.0, op="H-8")  # persistent rate tensor (avoids post-capture allocation; T-15)
        self.sync_from_torch()

    # -- state ------------------------------------------------------------------------------------------------------------
    def sync_from_torch(self) -> None:
        ctx = self.ctx
        m = self.mirror
        mean = pad_vector(m._mean.reshape(-1), self.dim_p, 0.0)
        var = pad_vector(m._var.reshape(-1), self.dim_p, 1.0)
        self.count = int(m.count)
        self._mean = ctx.upload_into(getattr(self, "_mean", None), mean, op="H-6")
        self._var = ctx.upload_into(getattr(self, "_var", None), var, op="H-6")
        self._refresh_derived()

    def sync_to_torch(self) -> None:
        ctx, m = self.ctx, self.mirror
        mean = ctx.download(self._mean, op="H-6", batch_sharded=False)[0, : self.dim]
        var = ctx.download(self._var, op="H-6", batch_sharded=False)[0, : self.dim]
        m._mean.copy_(mean.reshape(1, -1))
        m._var.copy_(var.reshape(1, -1))
        m._std.copy_(var.sqrt().reshape(1, -1))
        m.count.fill_(self.count)

    def _refresh_derived(self) -> None:
        ctx = self.ctx
        ttnn = ctx.ttnn
        self._std = ctx.put(getattr(self, "_std", None), ttnn.sqrt(self._var))
        self._std_eps = ctx.put(getattr(self, "_std_eps", None), ttnn.add(self._std, self.eps, **_acc(ttnn)))  # (std + eps)
        self._inv_std_eps = ctx.put(getattr(self, "_inv_std_eps", None), ttnn.reciprocal(self._std_eps))
        if ctx.is_bf16:
            self._mean_bf16 = ctx.put(getattr(self, "_mean_bf16", None), ttnn.typecast(self._mean, ttnn.bfloat16))
            self._inv_std_eps_bf16 = ctx.put(getattr(self, "_inv_std_eps_bf16", None), ttnn.typecast(self._inv_std_eps, ttnn.bfloat16))

    # -- compute ----------------------------------------------------------------------------------------------------------
    def forward(self, x: Any) -> Any:
        ttnn = self.ctx.ttnn
        if self.ctx.is_bf16 and x.dtype == ttnn.bfloat16:
            return ttnn.multiply(ttnn.subtract(x, self._mean_bf16), self._inv_std_eps_bf16)
        return ttnn.multiply(ttnn.subtract(x, self._mean, **_acc(ttnn)), self._inv_std_eps, **_acc(ttnn))

    def update(self, x: Any, rows: int) -> None:
        """Learn the statistics of the batch `x` ([rows, dim_p], batch-sharded); same recurrence as upstream `EmpiricalNormalization.update`.

        `rows` is the number of rows on ONE chip. On several chips the statistics are GLOBAL, like upstream under torch.distributed (normalization.py: the global
        mean first, then the local variances combined around it): the count is `rows * n_chips`, the chips' means are averaged and the variance is the average of
        `var_c + (mean_c - mean)^2` (all chips hold the same number of rows); the averages are the fp32 gather + sum of ADR-0004 A-1, so every chip ends with the
        same statistics bit for bit."""
        ctx = self.ctx
        ttnn = ctx.ttnn
        if not self.training or (self.until is not None and self.count >= self.until):
            return
        total = rows * ctx.n_chips
        self.count += total
        rate = ctx.upload_scalar_into(self._rate, total / self.count, op="H-8")  # persistent device tensor, trace-safe
        cfg = ctx.compute_cfg_fp32
        if x.dtype != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        mean_x = ttnn.mean(x, dim=0, keepdim=True, compute_kernel_config=cfg)
        centered = ttnn.subtract(x, mean_x, **_acc(ttnn))
        var_x = ttnn.mean(ttnn.square(centered), dim=0, keepdim=True, compute_kernel_config=cfg)  # two-pass variance (ttnn.var is 2e-4 off)
        if ctx.n_chips > 1:
            global_mean = ctx.mean_over_chips(mean_x)
            var_x = ctx.mean_over_chips(ttnn.add(var_x, ttnn.square(ttnn.subtract(mean_x, global_mean))))
            mean_x = global_mean
        delta_mean = ttnn.subtract(mean_x, self._mean, **_acc(ttnn))
        new_mean = ttnn.add(self._mean, ttnn.multiply(delta_mean, rate), **_acc(ttnn))
        # var += rate * (var_x - var + delta_mean * (mean_x - new_mean))
        inner = ttnn.add(ttnn.subtract(var_x, self._var, **_acc(ttnn)), ttnn.multiply(delta_mean, ttnn.subtract(mean_x, new_mean, **_acc(ttnn))), **_acc(ttnn))
        self._var = ctx.put(self._var, ttnn.add(self._var, ttnn.multiply(inner, rate), **_acc(ttnn)))  # in place: the act trace reads these buffers
        self._mean = ctx.put(self._mean, new_mean)
        self._refresh_derived()

    # -- host views (for tests / logging) ---------------------------------------------------------------------------------
    def host_stats(self) -> dict[str, Any]:
        ctx = self.ctx
        return {
            "mean": ctx.download(self._mean, op="H-6", batch_sharded=False)[0, : self.dim],
            "var": ctx.download(self._var, op="H-6", batch_sharded=False)[0, : self.dim],
            "std": ctx.download(self._std, op="H-6", batch_sharded=False)[0, : self.dim],
            "count": self.count,
        }


class TTLinear:
    """y = x @ W + b on padded tensors; W is stored as [in_p, out_p].

    `heads` > 1 (the output layer of a heteroscedastic actor: mean | std): the out_features are `heads` blocks of equal size and every block is padded on its own
    (out_p = heads * pad_up(out_features / heads)), so the blocks are tile-aligned column slices of the output."""

    def __init__(self, ctx: TTContext, mirror: Any, heads: int = 1, row_map: tuple | None = None) -> None:
        self.ctx, self.mirror, self.heads = ctx, mirror, heads
        self.in_features, self.out_features = mirror.in_features, mirror.out_features
        assert self.out_features % heads == 0, "the output blocks of a multi-head layer have the same size"
        self.in_p, self.out_p = pad_up(self.in_features), heads * pad_up(self.out_features // heads)
        # row_map = (device row of every input feature, padded input width): a head fed by image encoders, whose latent has another layout than torch's flatten (rsl_rl_tt/cnn.py)
        self.row_map = None
        if row_map is not None:
            assert heads == 1
            self.row_map, self.in_p = [int(r) for r in row_map[0]], row_map[1]
        self.sync_from_torch()

    # torch layout <-> padded device layout of this layer (also used for the Adam moments of a checkpoint)
    def weight_to_host(self, w: Any) -> Any:
        """torch weight layout [out, in] -> padded [in_p, out_p]."""
        if self.row_map is not None:
            return place_rows(w.t(), self.row_map, self.in_p, self.out_p)
        return pad_heads(w.t(), self.in_p, self.out_p, self.heads)

    def bias_to_host(self, b: Any) -> Any:
        return pad_heads(b.reshape(1, -1), 1, self.out_p, self.heads)

    def weight_from_host(self, w: Any) -> Any:
        if self.row_map is not None:
            return take_rows(w, self.row_map, self.out_features).t().contiguous()
        return unpad_heads(w, self.in_features, self.out_features, self.heads).t().contiguous()

    def bias_from_host(self, b: Any) -> Any:
        return unpad_heads(b, 1, self.out_features, self.heads)[0].contiguous()

    def sync_from_torch(self) -> None:
        w, b = linear_to_host(self.mirror.weight, self.mirror.bias, self.in_p, self.out_p, self.heads)
        if self.row_map is not None:
            w = self.weight_to_host(self.mirror.weight.detach())
        self.w = self.ctx.upload_into(getattr(self, "w", None), w, op="H-6")
        self.b = self.ctx.upload_into(getattr(self, "b", None), b, op="H-6")
        self.refresh_bf16()

    def refresh_bf16(self) -> None:
        """Refresh persistent bf16 shadow weights from fp32 master parameters (no-op in fp32 mode)."""
        if not self.ctx.is_bf16:
            return
        ttnn = self.ctx.ttnn
        self.w_bf16 = self.ctx.put(getattr(self, "w_bf16", None), ttnn.typecast(self.w, ttnn.bfloat16))
        self.b_bf16 = self.ctx.put(getattr(self, "b_bf16", None), ttnn.typecast(self.b, ttnn.bfloat16))

    def sync_to_torch(self) -> None:
        w = self.ctx.download(self.w, op="H-6", batch_sharded=False)
        b = self.ctx.download(self.b, op="H-6", batch_sharded=False)
        w_t, b_t = linear_from_host(w, b, self.out_features, self.in_features, self.heads) if self.row_map is None else (self.weight_from_host(w), self.bias_from_host(b))
        self.mirror.weight.data.copy_(w_t)
        self.mirror.bias.data.copy_(b_t)

    def forward(self, x: Any, *, activation: str | None = None, memory_config: Any = None) -> Any:
        w = self.w_bf16 if (self.ctx.is_bf16 and x.dtype == self.ctx.ttnn.bfloat16) else self.w
        b = self.b_bf16 if (self.ctx.is_bf16 and x.dtype == self.ctx.ttnn.bfloat16) else self.b
        return self.ctx.linear_fwd(x, w, b, activation=activation, memory_config=memory_config)


class TTMLP:
    """Linear + activation stack of an upstream `rsl_rl.modules.MLP` (last layer linear)."""

    def __init__(self, ctx: TTContext, mirror: Any, first_row_map: tuple | None = None) -> None:
        self.ctx = ctx
        self.layers: list[TTLinear] = []
        self.acts: list[str | None] = []  # activation after each linear (None for the last one)
        mods = list(mirror)
        # a trailing `Unflatten(-1, (heads, D))` (upstream's MLP for a distribution whose input_dim is a list, e.g. the heteroscedastic Gaussian: [2, A]) splits the
        # last Linear's output into `heads` blocks of D; on the device that is the layout of `TTLinear(heads=...)`
        self.heads = 1
        if len(mods) >= 2 and type(mods[-1]).__name__ == "Unflatten":
            size = tuple(mods[-1].unflattened_size)
            if type(mods[-2]).__name__ != "Linear" or mods[-1].dim not in (-1, 1) or len(size) != 2:
                raise NotImplementedError(f"MLP output reshape {mods[-1]} is outside the supported scope (Linear + Unflatten(-1, (heads, D)))")
            self.heads = size[0]
            mods = mods[:-1]
        for i, mod in enumerate(mods):
            if type(mod).__name__ == "Linear":
                last = i == len(mods) - 1
                self.layers.append(TTLinear(ctx, mod, heads=self.heads if last else 1, row_map=first_row_map if not self.layers else None))
                nxt = mods[i + 1] if i + 1 < len(mods) else None
                self.acts.append(_activation_name(nxt))
            elif i == 0 or not _is_activation(mod):
                raise NotImplementedError(f"MLP layer {type(mod).__name__} is outside the v1 scope (Linear + {ACTIVATIONS})")
        self.in_features = self.layers[0].in_features
        self.out_features = self.layers[-1].out_features

    def forward(self, x: Any) -> Any:
        ctx = self.ctx
        ttnn = ctx.ttnn
        if ctx.is_bf16 and x.dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, ttnn.bfloat16)
        for layer, act in zip(self.layers, self.acts):
            if act in ("relu", "tanh"):
                x = layer.forward(x, activation=act)
            elif act == "elu":
                x = ttnn.elu(layer.forward(x), alpha=1.0)
            else:
                x = layer.forward(x)
        if ctx.is_bf16 and x.dtype != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        return x

    def forward_train(self, x: Any) -> tuple[Any, list]:
        """Forward pass that keeps what the backward pass needs: per layer (input, activation output).
        All supported activations (ELU alpha=1, ReLU, tanh, identity) differentiate from `a` alone, so pre-activation `z` is not retained."""
        ctx = self.ctx
        ttnn = ctx.ttnn
        if ctx.is_bf16 and x.dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, ttnn.bfloat16)
        cache = []
        for layer, act in zip(self.layers, self.acts):
            if act in ("relu", "tanh"):
                a = layer.forward(x, activation=act)
            elif act == "elu":
                a = ttnn.elu(layer.forward(x), alpha=1.0)
            else:
                a = layer.forward(x)
            cache.append((x, a))
            x = a
        out = ttnn.typecast(x, ttnn.float32) if (ctx.is_bf16 and x.dtype != ttnn.float32) else x
        return out, cache

    def backward(self, cache: list, grad_out: Any, input_grad: bool = False) -> Any:
        """Hand-written VJP of the Linear + activation stack: returns [(dW [in_p, out_p], db [1, out_p])] per layer (with `input_grad`: that list and d loss / d input as a pair).

        Padding stays inert: padded inputs are zero (so padded rows of dW are zero), grad_out has zero padded columns (masked by the
        caller), and padded weight rows are zero (so no gradient leaks into padded hidden units)."""
        ctx = self.ctx
        ttnn = ctx.ttnn
        cfg_sum = ctx.compute_cfg_fp32
        U, UT = ttnn.UnaryWithParam, ttnn.UnaryOpType
        grads: list = [None] * len(self.layers)
        g = ttnn.typecast(grad_out, ttnn.bfloat16) if (ctx.is_bf16 and grad_out.dtype != ttnn.bfloat16) else grad_out
        for i in reversed(range(len(self.layers))):
            x_in, a = cache[i]
            act = self.acts[i]
            layer = self.layers[i]
            if act == "elu":
                # For ELU(alpha=1): a >= -1 always so a + 1 >= 0, and d elu(z)/dz = min(a + 1, 1) = relu_max(a + 1, 1).
                # Fused directly into the multiply (~2.5x faster than g * exp(min(z, 0)), identical fp32 error, no z cache).
                g = ttnn.multiply(g, a, input_tensor_b_activations=[U(UT.ADD_UNARY_SFPU, 1.0), U(UT.RELU_MAX, 1.0)])
            elif act == "tanh":
                g = ttnn.multiply(g, a, input_tensor_b_activations=[U(UT.SQUARE), U(UT.NEG), U(UT.ADD_UNARY_SFPU, 1.0)])
            elif act == "relu":
                g = ttnn.multiply(g, a, input_tensor_b_activations=[U(UT.GTZ)])
            dw = ctx.matmul_dw(x_in, g)
            db = ttnn.sum(g, dim=0, keepdim=True, compute_kernel_config=cfg_sum)
            if db.dtype != ttnn.float32:
                db = ttnn.typecast(db, ttnn.float32)
            grads[i] = (dw, db)
            if i > 0 or input_grad:
                w = layer.w_bf16 if (ctx.is_bf16 and g.dtype == ttnn.bfloat16) else layer.w
                g = ctx.matmul_dx(g, w)
        if input_grad and ctx.is_bf16 and g.dtype != ttnn.float32:
            g = ttnn.typecast(g, ttnn.float32)
        return (grads, g) if input_grad else grads

    def parameters(self) -> list:
        """Device parameter tensors in torch order: weight0, bias0, weight1, bias1, ..."""
        return [t for layer in self.layers for t in (layer.w, layer.b)]

    def set_parameters(self, values: list) -> None:
        """Write new parameter values into the persistent weight/bias tensors in place."""
        ctx = self.ctx
        for k, layer in enumerate(self.layers):
            layer.w, layer.b = ctx.put(layer.w, values[2 * k]), ctx.put(layer.b, values[2 * k + 1])
            layer.refresh_bf16()

    def sync_from_torch(self) -> None:
        for layer in self.layers:
            layer.sync_from_torch()

    def sync_to_torch(self) -> None:
        for layer in self.layers:
            layer.sync_to_torch()


def _activation_name(mod: Any) -> str | None:
    if mod is None:
        return None
    name = type(mod).__name__
    table = {"ELU": "elu", "ReLU": "relu", "Tanh": "tanh", "Identity": "identity"}
    if name not in table:
        if name == "Linear":
            return None
        raise NotImplementedError(f"activation {name} is outside the v1 scope {ACTIVATIONS}")
    if name == "ELU" and abs(getattr(mod, "alpha", 1.0) - 1.0) > 0:
        raise NotImplementedError("ELU with alpha != 1")
    return table[name]


def _is_activation(mod: Any) -> bool:
    return type(mod).__name__ in {"ELU", "ReLU", "Tanh", "Identity"}


class _GaussianOps:
    """Sampling and log-probability of a diagonal Gaussian from the tensors `std`, `two_var`, `log_prob_const` and `mask` of the object (each [1, A_p] for the
    state-independent distribution, [rows, A_p] for the per-row state of the heteroscedastic one: the same elementwise code broadcasts either way)."""

    def sample(self, mean: Any, noise: Any) -> Any:
        """mean + std * noise (the noise comes from the host generator in parity mode, allow-list H-4)."""
        ttnn = self.ctx.ttnn
        return ttnn.add(ttnn.multiply(noise, self.std), mean, **_acc(ttnn))

    def log_prob(self, actions: Any, mean: Any) -> Any:
        """Sum over the real action dims of  -(a - mean)^2 / (2 var) - log std - 0.5 log(2 pi); returns [rows, 1]."""
        ttnn = self.ctx.ttnn
        return self.log_prob_from_diff_sq(ttnn.square(ttnn.subtract(actions, mean, **_acc(ttnn))))

    def log_prob_from_diff(self, diff: Any) -> Any:
        """`log_prob` given diff = actions - mean (the backward pass needs diff as well)."""
        return self.log_prob_from_diff_sq(self.ctx.ttnn.square(diff))

    def log_prob_from_diff_sq(self, diff_sq: Any) -> Any:
        """`log_prob` given diff_sq = (actions - mean)^2 (reused by std gradient)."""
        ttnn = self.ctx.ttnn
        term = ttnn.subtract(ttnn.neg(ttnn.divide(diff_sq, self.two_var, **_acc(ttnn))), self.log_prob_const, **_acc(ttnn))
        return ttnn.sum(ttnn.multiply(term, self.mask), dim=-1, keepdim=True, compute_kernel_config=self.ctx.compute_cfg)


class TTGaussianDistribution(_GaussianOps):
    """State-independent diagonal Gaussian (std parameter [1, A_p]); padded action columns are masked out of log_prob / entropy."""

    per_row = False  # std is the same for every row (see TTHeteroscedasticGaussian)

    def __init__(self, ctx: TTContext, mirror: Any) -> None:
        if type(mirror).__name__ != "GaussianDistribution":
            raise NotImplementedError(f"{type(mirror).__name__} is not a state-independent GaussianDistribution (scalar/log std)")
        self.ctx, self.mirror = ctx, mirror
        self.dim = mirror.output_dim
        self.dim_p = pad_up(self.dim)
        self.std_type = mirror.std_type
        self.std_range = tuple(mirror.std_range)
        self.log_std_range = tuple(mirror.log_std_range)
        self.learn_std = (mirror.std_param if self.std_type == "scalar" else mirror.log_std_param).requires_grad
        self.mask = ctx.upload(mask_row(self.dim, self.dim_p), op="H-6", batch_sharded=False)
        self.sync_from_torch()

    # -- state ------------------------------------------------------------------------------------------------------------
    def _param(self) -> Any:
        return self.mirror.std_param if self.std_type == "scalar" else self.mirror.log_std_param

    def sync_from_torch(self) -> None:
        fill = 1.0 if self.std_type == "scalar" else 0.0  # padded columns: std = 1 (log std = 0), never trained, masked out of the sums
        self.param = self.ctx.upload_into(getattr(self, "param", None), pad_vector(self._param().detach(), self.dim_p, fill), op="H-6")
        self.refresh()

    def sync_to_torch(self) -> None:
        host = self.ctx.download(self.param, op="H-6", batch_sharded=False)[0, : self.dim]
        self._param().data.copy_(host)

    def refresh(self) -> None:
        """Recompute std, var and the log-prob / backward rows from the parameter (call after every parameter change). The derived tensors are
        PERSISTENT: they are written in place so that a captured trace keeps reading the current values."""
        ctx = self.ctx
        ttnn = ctx.ttnn
        put = lambda name, value: setattr(self, name, ctx.put(getattr(self, name, None), value))
        if self.std_type == "scalar":
            put("std", ttnn.clamp(self.param, min=self.std_range[0], max=self.std_range[1]))
            put("log_std", ttnn.log(self.std))
        else:
            put("log_std", ttnn.clamp(self.param, min=self.log_std_range[0], max=self.log_std_range[1]))
            put("std", ttnn.exp(self.log_std))
        put("var", ttnn.square(self.std))
        put("two_var", ttnn.multiply(self.var, 2.0))
        put("log_prob_const", ttnn.add(self.log_std, HALF_LOG_2PI, **_acc(ttnn)))  # log(std) + 0.5 log(2 pi), per action column
        # entropy per sample = sum_real (0.5 + 0.5 log(2 pi) + log std): identical for every row
        ent = ttnn.add(self.log_std, 0.5 + HALF_LOG_2PI, **_acc(ttnn))
        put("entropy_dev", ttnn.sum(ttnn.multiply(ent, self.mask), dim=-1, keepdim=True, compute_kernel_config=ctx.compute_cfg))
        # rows used by the backward pass (all masked, so padded action columns never receive a gradient)
        put("inv_std", ttnn.multiply(ttnn.reciprocal(self.std), self.mask))
        put("inv_var", ttnn.multiply(ttnn.reciprocal(self.var), self.mask))
        put("inv_std3", ttnn.multiply(self.inv_var, self.inv_std))
        # precomputed terms for fast log_prob_from_diff_sq: sum_real(-0.5 * diff^2 / var) - sum_real(log std + 0.5 log(2 pi))
        put("neg_half_inv_var", ttnn.multiply(self.inv_var, -0.5))
        put("neg_log_prob_const_sum", ttnn.neg(ttnn.sum(ttnn.multiply(self.log_prob_const, self.mask), dim=-1, keepdim=True, compute_kernel_config=ctx.compute_cfg)))
        # d(param) = d(std) * dstd/dparam * [param inside the clamp range] (torch clamp backward is inclusive)
        if self.std_type == "scalar":
            lo, hi = self.std_range
            inside = ttnn.multiply(ttnn.ge(self.param, lo), ttnn.le(self.param, hi))
            put("param_gate", ttnn.multiply(inside, self.mask))
        else:
            lo, hi = self.log_std_range
            inside = ttnn.multiply(ttnn.ge(self.param, lo), ttnn.le(self.param, hi))
            put("param_gate", ttnn.multiply(ttnn.multiply(inside, self.std), self.mask))  # dstd/dlog_std = std

    def log_prob_from_diff_sq(self, diff_sq: Any) -> Any:
        """Fast log_prob for state-independent Gaussian: 3 ops instead of 6 on [rows, A_p]."""
        ttnn = self.ctx.ttnn
        quad = ttnn.sum(ttnn.multiply(diff_sq, self.neg_half_inv_var), dim=-1, keepdim=True, compute_kernel_config=self.ctx.compute_cfg)
        return ttnn.add(quad, self.neg_log_prob_const_sum, **_acc(ttnn))

    def host_std(self) -> Any:
        return self.ctx.download(self.std, op="H-5", batch_sharded=False)[0, : self.dim]


class TTHeteroscedasticGaussian:
    """State-dependent diagonal Gaussian (upstream `HeteroscedasticGaussianDistribution`): the actor's output layer has two heads, the mean in output columns
    0..A_p and the std ("scalar") or log std ("log") in A_p..2 A_p, clamped to the std range. There is no parameter of its own: the per-row quantities of every
    forward pass are computed by `from_output` and handed around as a `HeteroState`. Padded action columns have std 1 and are masked out of every sum."""

    per_row = True
    learn_std = False  # no std parameter: the std head is part of the MLP

    def __init__(self, ctx: TTContext, mirror: Any) -> None:
        if type(mirror).__name__ != "HeteroscedasticGaussianDistribution":
            raise NotImplementedError(f"{type(mirror).__name__} is not a HeteroscedasticGaussianDistribution")
        self.ctx, self.mirror = ctx, mirror
        self.dim = mirror.output_dim
        self.dim_p = pad_up(self.dim)
        self.std_type = mirror.std_type
        self.std_range = tuple(mirror.std_range)
        self.log_std_range = tuple(mirror.log_std_range)
        self.mask = ctx.upload(mask_row(self.dim, self.dim_p), op="H-6", batch_sharded=False)
        self.pad_one = ctx.upload(1.0 - mask_row(self.dim, self.dim_p), op="H-6", batch_sharded=False)  # 1 in the padded columns: their std

    def sync_from_torch(self) -> None:
        pass  # no parameters of its own (they are the MLP's last layer)

    def sync_to_torch(self) -> None:
        pass

    def refresh(self) -> None:
        pass

    def from_output(self, out: Any) -> tuple[Any, "HeteroState"]:
        """Split the actor's output [rows, 2 A_p] into the mean [rows, A_p] and the per-row distribution state."""
        return out[:, : self.dim_p], HeteroState(self, out[:, self.dim_p : 2 * self.dim_p])


class HeteroState(_GaussianOps):
    """The per-row quantities of a heteroscedastic Gaussian for one batch of rows, computed on first use (the act step needs only std / two_var /
    log_prob_const, the update step the rest). All tensors are [rows, A_p]; `gate` is what the std head's raw output gradient is multiplied with
    (torch's clamp passes the gradient where lo <= raw <= hi, inclusive; for the "log" type the chain rule through exp adds the factor std)."""

    per_row = True
    learn_std = False

    def __init__(self, dist: TTHeteroscedasticGaussian, raw: Any) -> None:
        self.dist, self.ctx, self.raw, self.mask = dist, dist.ctx, raw, dist.mask
        self._cache: dict = {}

    def _get(self, key: str, make) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def std(self) -> Any:
        def make() -> Any:
            ttnn, d = self.ctx.ttnn, self.dist
            if d.std_type == "scalar":
                s = ttnn.clamp(self.raw, min=d.std_range[0], max=d.std_range[1])
                return ttnn.add(ttnn.multiply(s, d.mask), d.pad_one)
            return ttnn.exp(self.log_std)

        return self._get("std", make)

    @property
    def log_std(self) -> Any:
        def make() -> Any:
            ttnn, d = self.ctx.ttnn, self.dist
            if d.std_type == "scalar":
                return ttnn.log(self.std)
            return ttnn.multiply(ttnn.clamp(self.raw, min=d.log_std_range[0], max=d.log_std_range[1]), d.mask)

        return self._get("log_std", make)

    @property
    def var(self) -> Any:
        return self._get("var", lambda: self.ctx.ttnn.square(self.std))

    @property
    def two_var(self) -> Any:
        return self._get("two_var", lambda: self.ctx.ttnn.multiply(self.var, 2.0))

    @property
    def log_prob_const(self) -> Any:
        return self._get("log_prob_const", lambda: self.ctx.ttnn.add(self.log_std, HALF_LOG_2PI, **_acc(self.ctx.ttnn)))

    @property
    def inv_std(self) -> Any:
        return self._get("inv_std", lambda: self.ctx.ttnn.multiply(self.ctx.ttnn.reciprocal(self.std), self.mask))

    @property
    def inv_var(self) -> Any:
        return self._get("inv_var", lambda: self.ctx.ttnn.multiply(self.ctx.ttnn.reciprocal(self.var), self.mask))

    @property
    def inv_std3(self) -> Any:
        return self._get("inv_std3", lambda: self.ctx.ttnn.multiply(self.inv_var, self.inv_std))

    @property
    def gate(self) -> Any:
        def make() -> Any:
            ttnn, d = self.ctx.ttnn, self.dist
            lo, hi = d.std_range if d.std_type == "scalar" else d.log_std_range
            inside = ttnn.multiply(ttnn.ge(self.raw, lo), ttnn.le(self.raw, hi))
            if d.std_type == "log":
                inside = ttnn.multiply(inside, self.std)  # dstd / dlog_std = std
            return ttnn.multiply(inside, d.mask)

        return self._get("gate", make)

    @property
    def entropy_rows(self) -> Any:
        """Entropy of every row (summed over the real action dims): [rows, 1]."""

        def make() -> Any:
            ttnn = self.ctx.ttnn
            ent = ttnn.add(self.log_std, 0.5 + HALF_LOG_2PI, **_acc(ttnn))
            return ttnn.sum(ttnn.multiply(ent, self.mask), dim=-1, keepdim=True, compute_kernel_config=self.ctx.compute_cfg)

        return self._get("entropy_rows", make)

    @property
    def entropy_dev(self) -> Any:
        """Mean entropy over the rows: [1, 1] (upstream: `entropy_batch.mean()`)."""
        return self._get("entropy_dev", lambda: self.ctx.ttnn.mean(self.entropy_rows, dim=0, keepdim=True, compute_kernel_config=self.ctx.compute_cfg))

    def host_std(self) -> Any:
        return self.ctx.download(self.std, op="H-5")[:, : self.dist.dim]


def _make_distribution(ctx: TTContext, mirror: Any) -> Any:
    if mirror is None:
        return None
    name = type(mirror).__name__
    if name == "GaussianDistribution":
        return TTGaussianDistribution(ctx, mirror)
    if name == "HeteroscedasticGaussianDistribution":
        return TTHeteroscedasticGaussian(ctx, mirror)
    raise NotImplementedError(f"{name} is not supported by the TT port (GaussianDistribution, HeteroscedasticGaussianDistribution)")


class TTMLPModel:
    """Upstream `MLPModel` on device: obs groups -> (optional) empirical normalization -> MLP [-> Gaussian head]."""

    def __init__(self, ctx: TTContext, mirror: Any, cnn_batches: list[int] | None = None) -> None:
        """`cnn_batches`: the numbers of images per chip of the batches a model with image encoders will see (act step, mini-batch): the gather indices of the encoders are built for them."""
        self.ctx, self.mirror = ctx, mirror
        self.obs_groups_1d = list(mirror.obs_groups)
        self.obs_groups_2d = list(getattr(mirror, "obs_groups_2d", []))  # image groups of a `CNNModel`
        self.obs_groups = self.obs_groups_1d + self.obs_groups_2d  # (the identity of the observation set: models with the same groups share the stored observations)
        self.obs_dim = mirror.obs_dim  # the 1D features
        self.cnn: TTCNNStack | None = None
        self.cnn_cols: list[tuple[int, int]] = []  # (first column, width) of every image group in the staged observations
        first_row_map = None
        d1_p = pad_up(self.obs_dim) if self.obs_dim else 0
        self.obs_dim_p = d1_p
        if self.obs_groups_2d:
            if getattr(mirror, "is_recurrent", False):
                raise NotImplementedError("image encoders in a recurrent model are not supported")
            if cnn_batches is None:
                raise ValueError("a model with image observations needs the batch sizes its encoders will see (cnn_batches)")
            cnns, rows_map, latent_p, torch_off = [], [], d1_p, self.obs_dim
            rows_map += list(range(self.obs_dim))  # the 1D latent keeps its column
            for g, name in enumerate(self.obs_groups_2d):
                mod = mirror.cnns[name]
                enc = TTCNN(ctx, mod, tuple(mirror.obs_dims_2d[g]), int(mirror.obs_channels_2d[g]), cnn_batches)
                width = pad_up(enc.in_channels * enc.in_hw[0] * enc.in_hw[1])
                self.cnn_cols.append((self.obs_dim_p, width))
                self.obs_dim_p += width
                rows_map += [latent_p + r for r in enc.latent_rows()]  # torch's flatten feature i of this encoder -> its column in the device latent
                latent_p += enc.latent_p
                torch_off += int(mod.output_dim)
                cnns.append(enc)
            self.cnn = TTCNNStack(ctx, cnns)
            first_row_map = (rows_map, latent_p)
        else:
            self.obs_dim_p = pad_up(self.obs_dim)
        self.normalizer = TTEmpiricalNormalization(ctx, mirror.obs_normalizer, self.obs_dim) if mirror.obs_normalization and self.obs_dim else None
        self.mlp = TTMLP(ctx, mirror.mlp, first_row_map=first_row_map)
        self.recurrent = bool(getattr(mirror, "is_recurrent", False))
        self.rnn = TTRNN(ctx, mirror.rnn) if self.recurrent else None  # GRU / LSTM between the normalised observations and the MLP head (`RNNModel`)
        self.encoder = self.rnn if self.recurrent else self.cnn  # what holds the parameters beyond the MLP head's (RNN weights / convolution kernels): same interface
        self.state: list = []  # the hidden state of a recurrent model: persistent [rows, H_p] tensors per layer (GRU) / (h, c) per layer (LSTM), see `allocate_state`
        if self.cnn is None and self.mlp.in_features != (self.rnn.hidden if self.recurrent else self.obs_dim):
            raise NotImplementedError("only plain MLP models (mlp input == concatenated obs), RNN models (mlp input == rnn hidden) and CNN models are supported")
        self.distribution = _make_distribution(ctx, mirror.distribution)
        self.output_dim = self.distribution.dim if self.distribution is not None else self.mlp.out_features
        self.output_dim_p = pad_up(self.output_dim)
        self._obs_host_buf = None

    def _stage(self, obs: Any) -> Any:
        if self.cnn is None:
            buf = stage_obs(obs, self.obs_groups, self.obs_dim_p, out=self._obs_host_buf)
        else:
            buf = stage_obs_mixed(obs, self.obs_groups_1d, pad_up(self.obs_dim) if self.obs_dim else 0, self.obs_groups_2d, [w for _, w in self.cnn_cols], out=self._obs_host_buf)
        self._obs_host_buf = buf
        return buf

    # -- host staging (H-3 concat + H-1 upload) ---------------------------------------------------------------------------
    def obs_to_device(self, obs: Any, into: Any = None) -> Any:
        """H-3 concat + H-1 upload; with `into` the data is written in place into that persistent device tensor (a traced step reads it)."""
        ctx = self.ctx
        ctx.check_batch(obs[self.obs_groups[0]].shape[0], "number of environments / samples")
        buf = self._stage(obs)
        ctx.host_ops.count("H-3", buf.numel() * 4)
        return ctx.upload_into(into, buf, op="H-1", batch_sharded=True)

    def obs_to_device_rm(self, obs: Any, into: Any = None) -> Any:
        """Like `obs_to_device`, but into a ROW_MAJOR persistent tensor (cheap upload); the traced act step tilizes it on the device."""
        ctx = self.ctx
        ctx.check_batch(obs[self.obs_groups[0]].shape[0], "number of environments / samples")
        buf = self._stage(obs)
        ctx.host_ops.count("H-3", buf.numel() * 4)
        return ctx.upload_rm_into(into, buf, op="H-1", batch_sharded=True)

    # -- compute ----------------------------------------------------------------------------------------------------------
    def latent(self, obs_dev: Any) -> Any:
        if self.cnn is not None:
            return self._cnn_latent(obs_dev, train=False)[0]
        return self.normalizer.forward(obs_dev) if self.normalizer is not None else obs_dev

    def _cnn_latent(self, obs_dev: Any, train: bool) -> tuple[Any, list]:
        """The model's latent for observations with images: [normalised 1D features | the encoders' latents], and the encoders' caches (`train`)."""
        ttnn = self.ctx.ttnn
        d1_p = pad_up(self.obs_dim) if self.obs_dim else 0
        parts, caches = [], []
        if self.obs_dim:
            x1 = obs_dev[:, :d1_p]
            parts.append(self.normalizer.forward(x1) if self.normalizer is not None else x1)
        batch = obs_dev.shape[0]
        for enc, (off, width) in zip(self.cnn.stack, self.cnn_cols):
            latent, cache = enc.forward(obs_dev[:, off : off + width], batch, train)
            parts.append(latent)
            caches.append(cache)
        return (parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=1)), caches

    def allocate_state(self, rows: int) -> None:
        """The persistent hidden state of a recurrent model (zeros: upstream starts from `None`, which the RNN treats as zeros); allocated before any trace can be captured (T-15)."""
        if self.recurrent:
            self.state = self.rnn.zero_state(rows)

    def snapshot_state(self) -> list:
        ttnn = self.ctx.ttnn
        return [ttnn.multiply(s, 1.0) for s in self.state]

    def restore_state(self, saved: list) -> None:
        self.state = [self.ctx.put(s, v) for s, v in zip(self.state, saved)]

    def reset_state(self, keep: Any) -> None:
        """Upstream `reset(dones)`: the hidden state of the environments that were done is zeroed (`keep` = 1 - done, [rows, 1]); in place."""
        if self.recurrent:
            ttnn = self.ctx.ttnn
            self.state = [self.ctx.put(s, ttnn.multiply(s, keep)) for s in self.state]

    def forward(self, obs_dev: Any, advance: bool = True) -> Any:
        """MLP output on device ([rows, out_p]): the distribution mean for an actor, the value (column 0) for a critic. A recurrent model takes one step from its hidden state (`advance`: the state
        is updated IN PLACE; without it the step is computed and the state is left alone, like upstream's critic call in `compute_returns` that restores the state)."""
        if not self.recurrent:
            return self.mlp.forward(self.latent(obs_dev))
        h_top, new = self.rnn.step(self.latent(obs_dev), self.state)
        if advance:
            self.state = [self.ctx.put(s, v) for s, v in zip(self.state, new)]
        return self.mlp.forward(h_top)

    def sequence_forward_train(self, obs_steps: list, state0: list, keeps: list) -> tuple[Any, Any]:
        """Training forward over a whole sequence: `obs_steps[t]` = raw observations of step t ([E, d_p]), `state0` the state at the start (a list like `state`), `keeps[t]` = 1 - done of step t.
        Returns (MLP output of ALL steps stacked along the rows [T E, out_p], cache for `sequence_backward`)."""
        ttnn = self.ctx.ttnn
        outs, rnn_cache = self.rnn.forward_sequence([self.latent(o) for o in obs_steps], state0, keeps)
        latent = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=0)
        out, mlp_cache = self.mlp.forward_train(latent)
        return out, (mlp_cache, rnn_cache, len(outs))

    def sequence_backward(self, cache: Any, d_out: Any, keeps: list) -> tuple[list, list]:
        """(gradients of the MLP head [(dW, db)] per layer, gradients of the RNN parameters in `rnn.parameters()` order) for d loss / d output of all steps."""
        ttnn = self.ctx.ttnn
        mlp_cache, rnn_cache, steps = cache
        mlp_grads, d_latent = self.mlp.backward(mlp_cache, d_out, input_grad=True)
        rows = d_latent.shape[0] // steps
        d_steps = [d_latent[t * rows : (t + 1) * rows, :] for t in range(steps)]
        rnn_grads, _ = self.rnn.backward_sequence(rnn_cache, d_steps, keeps)
        return mlp_grads, rnn_grads

    def forward_train(self, obs_dev: Any) -> tuple[Any, Any]:
        if self.cnn is not None:
            latent, caches = self._cnn_latent(obs_dev, train=True)
            out, mlp_cache = self.mlp.forward_train(latent)
            return out, ("cnn", mlp_cache, caches, obs_dev.shape[0])
        return self.mlp.forward_train(self.latent(obs_dev))

    def backward(self, cache: Any, d_out: Any) -> tuple[list, list]:
        """(gradients of the MLP head [(dW, db)] per layer, gradients of the encoder parameters in `encoder.parameters()` order: empty for a plain MLP model) for d loss / d output."""
        if not (isinstance(cache, tuple) and cache and cache[0] == "cnn"):
            return self.mlp.backward(cache, d_out), []
        _, mlp_cache, caches, batch = cache
        mlp_grads, d_latent = self.mlp.backward(mlp_cache, d_out, input_grad=True)
        grads, col = [], pad_up(self.obs_dim) if self.obs_dim else 0
        for enc, cache_g in zip(self.cnn.stack, caches):
            grads += enc.backward(cache_g, d_latent[:, col : col + enc.latent_p], batch)
            col += enc.latent_p
        return mlp_grads, grads

    def policy_forward(self, obs_dev: Any) -> tuple[Any, Any]:
        """Actor forward pass: (mean [rows, A_p], distribution state). The state is the (state-independent) distribution itself or, for a heteroscedastic
        distribution, the per-row `HeteroState`; both have the attributes the losses use (std, var, log_std, inv_var, ..., log_prob, sample)."""
        out = self.forward(obs_dev)
        if self.distribution.per_row:
            return self.distribution.from_output(out)
        return out, self.distribution

    def policy_forward_train(self, obs_dev: Any) -> tuple[Any, Any, list]:
        out, cache = self.forward_train(obs_dev)
        if self.distribution.per_row:
            mean, state = self.distribution.from_output(out)
            return mean, state, cache
        return out, self.distribution, cache

    def update_normalization(self, obs_dev: Any, rows: int) -> None:
        if self.normalizer is not None:
            self.normalizer.update(obs_dev[:, : pad_up(self.obs_dim)] if self.cnn is not None else obs_dev, rows)

    def set_training(self, training: bool) -> None:
        if self.normalizer is not None:
            self.normalizer.training = training

    # -- mirror synchronisation (H-6) -------------------------------------------------------------------------------------
    def sync_from_torch(self) -> None:
        if self.normalizer is not None:
            self.normalizer.sync_from_torch()
        self.mlp.sync_from_torch()
        if self.encoder is not None:
            self.encoder.sync_from_torch()
        if self.distribution is not None:
            self.distribution.sync_from_torch()

    def sync_to_torch(self) -> None:
        if self.normalizer is not None:
            self.normalizer.sync_to_torch()
        self.mlp.sync_to_torch()
        if self.encoder is not None:
            self.encoder.sync_to_torch()
        if self.distribution is not None:
            self.distribution.sync_to_torch()
