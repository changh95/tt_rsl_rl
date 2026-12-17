# SPDX-License-Identifier: BSD-3-Clause
"""Train the test envs with the UNMODIFIED upstream OnPolicyRunner + `rsl_rl_tt.ppo:TTPPO` on one chip and compare with the golden baselines (BRIEF Phase 4).

Device job: run ONLY through the wrapper (one process, runs executed one after the other on the open 1x1 mesh):

    scripts/tt_run.sh --chips 16 --timeout 3600 --tag train -- python scripts/train_tt.py [--envs cartpole ...] [--seeds 0 1 2] [--iterations N]

Writes `<out>/<env>/seed<k>.csv` (same columns as the golden CSVs), `<out>/summary.json` (wall times, final rewards, the Phase 4 criterion per env) and
`<out>/<env>_vs_golden.png`. Full run directories (config.json, checkpoints) go to `--runs-dir` (.run/tt_runs, not committed).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rsl_rl_tt.testing.envs import ENV_NAMES, IMAGE_ENV_CLASSES, RECURRENT_ENV_CLASSES  # noqa: E402
from rsl_rl_tt.testing.golden import GOLDEN_DIR, final_reward, load_curve, tt_vs_golden  # noqa: E402
from rsl_rl_tt.testing.reference import DISTILL_ITERATIONS, REF_SPECS, SAC_SPECS, train_distillation, train_reference, train_sac, with_rnd, with_symmetry  # noqa: E402


TT_LABEL = "1 chip"


def plot(env_name: str, seeds, tt_dir: Path, out_png: Path, golden_dir: Path = GOLDEN_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for seed in seeds:
        g = load_curve(env_name, seed, golden_dir)
        gc = "Training/mean_reward" if (g and "Training/mean_reward" in g[-1]) else "Train/mean_reward"
        ax.plot([r["iteration"] for r in g if r.get(gc) is not None], [r[gc] for r in g if r.get(gc) is not None], color="0.65", linewidth=1.0, label="upstream CPU (golden)" if seed == seeds[0] else None)
        t = load_curve(env_name, seed, tt_dir)
        tc = "Training/mean_reward" if (t and "Training/mean_reward" in t[-1]) else "Train/mean_reward"
        ax.plot([r["iteration"] for r in t if r.get(tc) is not None], [r[tc] for r in t if r.get(tc) is not None], linewidth=1.2, label=f"TT {TT_LABEL}, seed {seed}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("mean_reward")
    ax.set_title(f"{env_name}: TT ({TT_LABEL}) vs upstream CPU golden curves")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", nargs="+", default=None, choices=ENV_NAMES + tuple(RECURRENT_ENV_CLASSES) + tuple(IMAGE_ENV_CLASSES), help="default: the three standard envs (with --rnn: cartpole_po; with --cnn: cartpole_img)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4, help="torch threads for the host-side work (env, noise, permutation)")
    ap.add_argument("--trace", action="store_true", help="use the traced path (Phase 5: act step and mini-batch step captured once and replayed)")
    ap.add_argument("--fidelity", default="HiFi4", help="matmul/reduction math fidelity; anything but HiFi4 is a Phase 5 precision experiment")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32", help="working activation/matmul dtype (float32 default; bfloat16 opt-in mixed precision)")
    ap.add_argument("--device-rng", action="store_true", help="sample action noise on device instead of host torch.randn (performance mode)")
    ap.add_argument("--mesh", default="1x1", help="mesh shape RxC of the chips of this job (Phase 6 data parallel): 1x1, 1x2, 2x4")
    ap.add_argument("--distribution", default="GaussianDistribution", help='action distribution of the actor, e.g. "HeteroscedasticGaussianDistribution" (Phase 8.1)')
    ap.add_argument("--std-type", default="scalar", choices=("scalar", "log"))
    ap.add_argument("--rnd", action="store_true", help="Random Network Distillation (Phase 8.2: reference.with_rnd; the golden curves must have been made with the same flag)")
    ap.add_argument("--symmetry", action="store_true", help="symmetry augmentation + mirror loss (Phase 8.3: reference.with_symmetry; the golden curves must have been made with the same flag)")
    ap.add_argument("--rnn", choices=("gru", "lstm"), default=None, help="recurrent actor and critic (Phase 8.5: the partially observable cart-pole with a GRU / LSTM; the golden curves must have been made with the same flag)")
    ap.add_argument("--cnn", action="store_true", help="CNN image encoder actor and critic (Phase 8.6: cartpole_img; the golden curves must have been made with the same flag)")
    ap.add_argument("--distill", action="store_true", help="distillation (Phase 8.4: `rsl_rl_tt.distillation:TTDistillation`; the golden curves must have been made with the same flag and teachers)")
    ap.add_argument("--sac", action="store_true", help="off-policy Soft Actor-Critic (Phase 8.7: `rsl_rl_tt.sac:TTSAC`; the golden curves must have been made with the same flag)")
    ap.add_argument("--critic-loss", choices=("categorical", "mse"), default=None, help="override SAC critic_loss_type (--sac)")
    ap.add_argument("--teachers", default=str(REPO / ".run" / "teachers"), help="directory of the teacher checkpoints <env>.pt (made by `scripts/train_reference.py --distill`)")
    ap.add_argument("--golden", default=str(GOLDEN_DIR), help="directory of the upstream reference curves to compare with (must have been produced with the same --distribution / --std-type)")
    ap.add_argument("--out", default=str(REPO / "docs" / "porting" / "tt_runs"))
    ap.add_argument("--runs-dir", default=str(REPO / ".run" / "tt_runs"))
    args = ap.parse_args()
    args.envs = args.envs or (["cartpole_po"] if args.rnn else ["cartpole_img"] if args.cnn else list(ENV_NAMES))
    rows, cols = (int(v) for v in args.mesh.split("x"))
    chips = rows * cols
    tt_cfg = {
        "trace": args.trace, "math_fidelity": args.fidelity, "dtype": args.dtype, "device_rng": args.device_rng,
        "mesh_shape": [rows, cols], **({"replica_check_interval": 10} if chips > 1 else {}),
    }

    global TT_LABEL
    TT_LABEL = "1 chip" if chips == 1 else f"{chips} chips ({args.mesh})"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    host_tag = os.environ.get("TT_HOST_NAME", "blackhole")
    alg_label = "TTSAC" if args.sac else ("TTDistillation" if args.distill else "TTPPO")
    runner_label = "OffPolicyRunner" if args.sac else ("DistillationRunner" if args.distill else "OnPolicyRunner")
    summary: dict = {
        "backend": f"{alg_label} on {'one Blackhole chip' if chips == 1 else f'a {args.mesh} mesh of {chips} Blackhole chips, data parallel'} ({host_tag}), {args.dtype}, math fidelity {args.fidelity}, {'traced' if args.trace else 'eager'}, unmodified {runner_label}",
        "envs": {},
    }
    t_all = time.time()
    for env_name in args.envs:
        (out / env_name).mkdir(exist_ok=True)
        per_seed = {}
        for seed in args.seeds:
            log_dir = os.path.join(args.runs_dir, env_name, f"seed{seed}")
            if os.path.isdir(log_dir):
                shutil.rmtree(log_dir)  # our own output directory under --runs-dir
            if args.sac:
                spec = SAC_SPECS[env_name]
                info = train_sac(env_name, seed, log_dir, iterations=args.iterations, spec=spec, num_threads=args.threads, critic_loss_type=args.critic_loss, tt=True, tt_cfg=tt_cfg)
            else:
                spec = dataclasses.replace(REF_SPECS[env_name], distribution=args.distribution, std_type=args.std_type)
                if args.rnn:
                    from rsl_rl_tt.testing.reference import recurrent_e2e_spec

                    spec = recurrent_e2e_spec(env_name, args.rnn)
                if args.rnd:
                    spec = with_rnd(env_name, spec)
                if args.symmetry:
                    spec = with_symmetry(env_name, spec)
                if args.distill:
                    info = train_distillation(env_name, seed, log_dir, os.path.join(args.teachers, f"{env_name}.pt"), iterations=args.iterations or DISTILL_ITERATIONS[env_name], spec=spec,
                                              num_threads=args.threads, tt=True, tt_cfg=tt_cfg)
                else:
                    info = train_reference(env_name, seed, log_dir, iterations=args.iterations, spec=spec, num_threads=args.threads, tt=True, tt_cfg=tt_cfg)
            shutil.copyfile(os.path.join(log_dir, "metrics.csv"), out / env_name / f"seed{seed}.csv")
            rows = load_curve(env_name, seed, out)
            per_seed[str(seed)] = {"iterations": info["iterations"], "wall_s": round(info["wall_s"], 1), "final_reward": final_reward(rows)}
            print(f"done {env_name} seed {seed}: {info['wall_s']:.0f} s, final reward {per_seed[str(seed)]['final_reward']:.2f}", flush=True)
        entry = {"seeds": per_seed, "num_envs": spec.num_envs, "num_steps_per_env": spec.num_steps}
        entry["criterion"] = tt_vs_golden(env_name, args.seeds, out, Path(args.golden))
        summary["envs"][env_name] = entry
        plot(env_name, args.seeds, out, out / f"{env_name}_vs_golden.png", Path(args.golden))
        print(env_name, json.dumps(entry["criterion"]), flush=True)
    summary["total_wall_s"] = round(time.time() - t_all, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
