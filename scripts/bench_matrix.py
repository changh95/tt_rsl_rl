# SPDX-License-Identifier: BSD-3-Clause
"""Phase 5 benchmark: algorithm cost per training iteration (rollout + update) for a given num_envs x hidden-size configuration, upstream CPU vs TTPPO.

The environment is a NULL env (pre-generated random observations, constant dones) so that only the algorithm is measured; the cost of the real
CPU environments is reported by `--env-cost` (tracking12 step time at that size). Shapes follow the tracking12 task (actor obs 36, critic obs 36 + 48
privileged, 12 actions); 24 steps per env, 4 mini-batches, 5 epochs (upstream defaults).

Device job (backend tt): run ONLY through the wrapper:

    scripts/tt_run.sh --chips 16 --timeout 3000 --tag bench -- python scripts/bench_matrix.py --backend tt --envs 4096 --hidden 512 256 128 [--profile] [--trace ...]
    python scripts/bench_matrix.py --backend cpu --envs 4096 --hidden 512 256 128          # host only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rsl_rl.env import VecEnv  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from rsl_rl_tt.testing.reference import CSV_LOGGER, make_train_cfg, RefSpec, REF_SPECS  # noqa: E402


class NullEnv(VecEnv):
    num_actions = 12

    def __init__(self, num_envs: int, seed: int = 0, device: str = "cpu") -> None:
        g = torch.Generator().manual_seed(seed)
        self.num_envs, self.device, self.cfg = num_envs, device, {}
        self.max_episode_length = 1000
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._obs = TensorDict(
            {"policy": torch.randn(num_envs, 36, generator=g).to(device), "privileged": torch.randn(num_envs, 48, generator=g).to(device)},
            batch_size=[num_envs],
            device=device,
        )
        self._rewards = (torch.randn(num_envs, generator=g) * 0.1).to(device)
        self._dones = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._extras = {"time_outs": torch.zeros(num_envs, dtype=torch.bool, device=device)}

    def get_observations(self):
        return self._obs

    def step(self, actions):
        return self._obs, self._rewards, self._dones, dict(self._extras)


def env_step_cost_ms(num_envs: int, steps: int = 24, repeats: int = 3) -> float:
    """Median wall time (ms) of `steps` steps of the real CPU tracking12 environment at this size (host only; what a real env adds to an iteration)."""
    from rsl_rl_tt.testing.envs import make_env

    env = make_env("tracking12", num_envs, seed=0)
    actions = torch.zeros(num_envs, env.num_actions)
    times = []
    for _ in range(repeats + 1):
        t0 = time.perf_counter()
        for _ in range(steps):
            env.step(actions)
        times.append(time.perf_counter() - t0)
    return statistics.median(times[1:]) * 1e3


def build(
    backend: str,
    num_envs: int,
    hidden: list[int],
    steps: int = 24,
    trace: bool = False,
    mini_batches: int | None = None,
    fidelity: str = "HiFi4",
    mesh: tuple[int, int] = (1, 1),
    mixed_precision: bool = False,
    dtype: str = "float32",
    device_rng: bool = False,
):
    algorithm = {
        **REF_SPECS["tracking12"].algorithm,
        **({"num_mini_batches": mini_batches} if mini_batches else {}),
        **({"use_mixed_precision": True} if mixed_precision else {}),
    }
    spec = RefSpec(num_envs=num_envs, num_steps=steps, iterations=1, hidden=tuple(hidden), algorithm=algorithm)
    torch.manual_seed(0)
    device = "cuda:0" if backend == "cuda" else "cpu"
    env = NullEnv(num_envs, device=device)
    cfg = make_train_cfg("tracking12", spec, logger=None)
    cfg["check_for_nan"] = False  # the real runner checks env tensors on the host; not part of the algorithm cost
    if backend == "tt":
        cfg["algorithm"]["class_name"] = "rsl_rl_tt.ppo:TTPPO"
        cfg["algorithm"]["tt_cfg"] = {
            "mesh_shape": list(mesh),
            "math_fidelity": fidelity,
            "dtype": dtype,
            "device_rng": device_rng,
            **({"trace": True} if trace else {}),
        }
    return OnPolicyRunner(env, cfg, log_dir=None, device=device), env, spec


def run_iterations(alg, env, spec, iters: int, warmup: int) -> dict:
    alg.train_mode()
    obs = env.get_observations()
    is_cuda = str(env.device).startswith("cuda")
    sync = torch.cuda.synchronize if is_cuda else (lambda: None)
    rows = []
    timer = getattr(alg, "timer", None)
    for it in range(warmup + iters):
        if timer is not None and it == warmup:
            timer.reset()
        sync()
        t0 = time.perf_counter()
        t_act = t_env = t_proc = 0.0
        with torch.inference_mode():
            for _ in range(spec.num_steps):
                sync()
                a0 = time.perf_counter()
                actions = alg.act(obs)
                sync()
                a1 = time.perf_counter()
                obs, rewards, dones, extras = env.step(actions)
                sync()
                a2 = time.perf_counter()
                alg.process_env_step(obs, rewards, dones, extras)
                sync()
                a3 = time.perf_counter()
                t_act, t_env, t_proc = t_act + (a1 - a0), t_env + (a2 - a1), t_proc + (a3 - a2)
            r0 = time.perf_counter()
            alg.compute_returns(obs)
            sync()
            t_ret = time.perf_counter() - r0
        u0 = time.perf_counter()
        alg.update()
        sync()
        t_upd = time.perf_counter() - u0
        rows.append({"act": t_act, "env": t_env, "process": t_proc, "returns": t_ret, "update": t_upd, "total": time.perf_counter() - t0})
        print(f"  iteration {it}{' (warm-up)' if it < warmup else ''}: " + ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in rows[-1].items()), flush=True)
    med = {k: statistics.median(r[k] for r in rows[warmup:]) * 1e3 for k in rows[0]}
    out = {k + "_ms": v for k, v in med.items()}
    out["env_steps_per_s"] = spec.num_envs * spec.num_steps / (med["total"] / 1e3)
    if timer is not None and timer.enabled:
        out["sections"] = timer.report()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("cpu", "tt", "cuda"), required=True)
    ap.add_argument("--envs", type=int, required=True)
    ap.add_argument("--hidden", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--profile", action="store_true", help="TT only: time the sections of the TT path (adds device syncs; use for the breakdown, not for headline numbers)")
    ap.add_argument("--trace", action="store_true", help="TT only: use the traced path (Phase 5)")
    ap.add_argument("--threads", type=int, default=16, help="torch threads (CPU backend and host-side work)")
    ap.add_argument("--mini-batches", type=int, default=None, help="override num_mini_batches (upstream default 4); the matrix at 65536 envs may need more to fit the device memory")
    ap.add_argument("--fidelity", default="HiFi4", help="TT only: math fidelity of matmuls/reductions (precision experiment when not HiFi4)")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32", help="TT only: working activation/matmul dtype (float32 default, bfloat16 opt-in)")
    ap.add_argument("--device-rng", action="store_true", help="TT only: sample action noise on device (performance mode, BRIEF 3.5)")
    ap.add_argument("--mesh", default="1x1", help="TT only: mesh shape RxC of the chips of this job (Phase 6: 1x1, 1x2 with --chips 16,17, 2x4 with all eight); num_envs is the TOTAL over the chips")
    ap.add_argument("--tf32", action="store_true", help="CUDA only: enable TF32 matmul (Isaac Lab default)")
    ap.add_argument("--bf16-amp", action="store_true", help="CUDA only: enable upstream PPO use_mixed_precision=True (bf16 autocast)")
    ap.add_argument("--env-cost", action="store_true", help="host only: time the real CPU tracking12 environment at this size instead of the algorithm")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.backend == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    if args.env_cost:
        res = {"num_envs": args.envs, "num_steps": args.steps, "env_step_ms_per_iteration": env_step_cost_ms(args.envs, args.steps)}
        print(json.dumps(res, indent=1))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2))
        return
    mesh = tuple(int(v) for v in args.mesh.split("x"))
    runner, env, spec = build(args.backend, args.envs, args.hidden, args.steps, args.trace, args.mini_batches, args.fidelity, mesh, mixed_precision=args.bf16_amp, dtype=args.dtype, device_rng=args.device_rng)
    if args.backend == "tt" and args.profile:
        runner.alg.timer.enabled = True
    print(f"backend={args.backend} envs={args.envs} hidden={args.hidden} steps={args.steps} trace={args.trace} profile={args.profile} mini_batches={args.mini_batches or 4} dtype={args.dtype} device_rng={args.device_rng}", flush=True)
    res = run_iterations(runner.alg, env, spec, args.iters, args.warmup)
    res.update({
        "backend": args.backend, "num_envs": args.envs, "hidden": args.hidden, "num_steps": args.steps,
        "trace": args.trace, "profile": args.profile, "mini_batches": args.mini_batches or 4,
        "fidelity": args.fidelity, "dtype": args.dtype, "device_rng": args.device_rng, "mesh": args.mesh, "chips": mesh[0] * mesh[1],
        **({"tf32": bool(args.tf32), "bf16_amp": bool(args.bf16_amp), "gpu_name": torch.cuda.get_device_name(0)} if args.backend == "cuda" else {}),
    })
    if args.backend == "tt":
        res["host_ops"] = runner.alg.ctx.host_ops.snapshot()
    print(json.dumps({k: v for k, v in res.items() if k != "sections"}, indent=1))
    for name, v in (res.get("sections") or {}).items():
        print(f"  {name:32s} {v['ms_per_call']:9.2f} ms/call x {v['calls']:4d} = {v['total_ms']:9.1f} ms")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
