# SPDX-License-Identifier: BSD-3-Clause
"""Demo: teach a Unitree G1 to walk with PPO. The physics (MuJoCo, the G1 model of MuJoCo Menagerie) runs on the CPU, thousands of robots at once; the policy is trained on the
Tenstorrent tray, by default on ALL EIGHT chips (`--mesh 2x4`, data parallel), through the unmodified upstream `OnPolicyRunner` and `rsl_rl_tt.ppo:TTPPO`.

    scripts/fetch_g1_model.sh                                          # once: the G1 model (38 MB, git-ignored)
    # all eight chips (device job: only through the wrapper); num_envs must be a multiple of 8 x 32 = 256
    scripts/tt_run.sh --timeout 14400 --tag g1 -- python scripts/train_g1_demo.py --mesh 2x4 --envs 8192 --iterations 1500 --out docs/porting/demo_g1/tt_8chips
    # one chip, or upstream PPO on the CPU for comparison
    scripts/tt_run.sh --chips 16 --timeout 14400 --tag g1 -- python scripts/train_g1_demo.py --mesh 1x1 --envs 4096 --iterations 300 --out docs/porting/demo_g1/tt_1chip
    python scripts/train_g1_demo.py --backend cpu --envs 4096 --iterations 100 --out docs/porting/demo_g1/cpu

Writes `<out>/metrics.csv` (every scalar of the upstream logger, incl. `Metrics/forward_speed`, `Metrics/command_vx`, `Episode_Termination/fell`, every reward term), `summary.json` (time
breakdown: CPU simulation vs the rest) and the checkpoints `model_<it>.pt` (upstream format) in `--runs-dir`. Then `scripts/render_g1_demo.py` makes the video.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from rsl_rl_tt.bridge.config import tt_agent_cfg  # noqa: E402
from rsl_rl_tt.demos.g1_cfg import g1_train_cfg  # noqa: E402
from rsl_rl_tt.demos.mujoco_g1 import MujocoG1VecEnv  # noqa: E402


def main() -> None:
    default_mesh = os.environ.get("TT_MAX_MESH_SHAPE", "1x1")
    default_threads = min(60, max(1, (os.cpu_count() or 8) - 2))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("tt", "cpu"), default="tt")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=24, help="steps per environment per iteration")
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--mesh", default=default_mesh, help="TT: mesh shape RxC of the chips of this job (1x1, 1x2, 1x4, 2x4; must match --chips of tt_run.sh)")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--init-std", type=float, default=0.8)
    ap.add_argument("--entropy", type=float, default=0.005)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env-threads", type=int, default=default_threads, help="threads of the multithreaded MuJoCo rollout")
    ap.add_argument("--threads", type=int, default=8, help="torch threads of the host-side work")
    ap.add_argument("--save-interval", type=int, default=100)
    ap.add_argument("--resume", default=None, help="resume from a saved checkpoint (e.g. .run/g1/tt_1chip_p150a/model_1000.pt) up to --iterations")
    ap.add_argument("--profile", action="store_true", help="TT: time the sections of the TT path (device synchronisation at every section boundary: a few % slower); 3 warm-up iterations first")
    ap.add_argument("--out", required=True, help="directory of metrics.csv and summary.json")
    ap.add_argument("--runs-dir", default=None, help="checkpoint directory (default .run/g1/<name of --out>, not committed)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs_dir or REPO / ".run" / "g1" / out.name)
    prev_rows: list[dict] = []
    prev_wall = 0.0
    if args.resume:
        runs.mkdir(parents=True, exist_ok=True)
    else:
        shutil.rmtree(runs, ignore_errors=True)
        runs.mkdir(parents=True)

    env = MujocoG1VecEnv(args.envs, seed=args.seed, num_threads=args.env_threads)
    cfg = g1_train_cfg(num_steps=args.steps, hidden=tuple(args.hidden), init_std=args.init_std, learning_rate=args.lr, entropy_coef=args.entropy, save_interval=args.save_interval)
    rows, cols = (int(v) for v in args.mesh.split("x"))
    if args.backend == "tt":
        cfg = tt_agent_cfg(cfg, mesh_shape=(rows, cols), trace=not args.no_trace)
    torch.manual_seed(args.seed)
    runner = OnPolicyRunner(env, cfg, log_dir=str(runs), device="cpu")
    n_iters = args.iterations
    if args.resume:
        runner.load(args.resume, map_location="cpu")
        loaded_it = int(runner.current_learning_iteration)
        old_csv = runs / "metrics.csv"
        if old_csv.is_file():
            prev_rows = [r for r in csv.DictReader(open(old_csv)) if int(r["iteration"]) <= loaded_it]
            if prev_rows:
                prev_wall = float(prev_rows[-1]["wall_s"])
        runner.current_learning_iteration = loaded_it + 1
        n_iters = max(0, args.iterations - runner.current_learning_iteration)
        print(f"resuming from {args.resume} (iter {loaded_it} -> {args.iterations - 1}, {n_iters} remaining iterations)", flush=True)
    print(f"{args.backend}: {args.envs} environments x {args.steps} steps = {args.envs * args.steps} samples per iteration, {args.iterations} iterations", flush=True)

    if args.profile and hasattr(runner.alg, "timer"):
        runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)  # warm-up: JIT, program cache, trace capture
        runner.alg.timer.enabled = True
        runner.alg.timer.reset()
        env.step_seconds = 0.0
    t0 = time.perf_counter()
    try:
        runner.learn(num_learning_iterations=n_iters, init_at_random_ep_len=True)
    finally:
        wall = time.perf_counter() - t0
        if hasattr(runner.alg, "release_traces"):
            runner.alg.release_traces()
    if prev_rows:
        new_rows = list(csv.DictReader(open(runs / "metrics.csv")))
        for r in new_rows:
            r["wall_s"] = f"{prev_wall + float(r['wall_s']):.3f}"
        cols_all = list(prev_rows[0].keys())
        for k in (new_rows[0].keys() if new_rows else []):
            if k not in cols_all:
                cols_all.append(k)
        merged = prev_rows + new_rows
        for dst in (runs / "metrics.csv", out / "metrics.csv"):
            with open(dst, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols_all, restval="")
                w.writeheader()
                w.writerows(merged)
    else:
        shutil.copyfile(runs / "metrics.csv", out / "metrics.csv")

    rows_ = list(csv.DictReader(open(out / "metrics.csv")))
    last = rows_[-10:]
    mean = lambda col: sum(float(r[col]) for r in last if r.get(col) not in (None, "")) / max(1, sum(1 for r in last if r.get(col) not in (None, "")))
    final_cols = ("Train/mean_reward", "Train/mean_episode_length", "Metrics/forward_speed", "Metrics/command_vx", "Episode_Termination/fell")
    total_wall = prev_wall + wall if prev_rows else wall
    measured_iters = n_iters if args.resume else args.iterations
    summary = {
        "backend": (f"tt {args.mesh} ({'traced' if not args.no_trace else 'eager'}, {rows * cols} chips)" if args.backend == "tt" else "cpu (upstream PPO)"),
        "num_envs": args.envs, "steps_per_iteration": args.steps, "iterations": args.iterations, "samples": args.envs * args.steps * args.iterations,
        "hidden": args.hidden, "seed": args.seed, "wall_s": round(total_wall, 1), "seconds_per_iteration": round(wall / max(1, measured_iters), 3),
        "cpu_simulation_s": round(env.step_seconds * (args.iterations / max(1, measured_iters)), 1),
        "algorithm_s": round((wall - env.step_seconds) * (args.iterations / max(1, measured_iters)), 1),
        "final": {c: round(mean(c), 3) for c in final_cols if c in rows_[-1]}, "env_threads": env.num_threads,
    }
    if args.profile and hasattr(runner.alg, "timer"):
        summary["sections_ms_per_iteration"] = {k: round(v["total_ms"] / args.iterations, 1) for k, v in runner.alg.timer.report().items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    main()
