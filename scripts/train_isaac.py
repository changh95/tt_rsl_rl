# SPDX-License-Identifier: BSD-3-Clause
"""Train on the Tenstorrent tray with the environment on ANOTHER host (Isaac Lab on a GPU machine) or in another process (Phase 7, ADR-0003).

The unmodified upstream `OnPolicyRunner` runs here with `rsl_rl_tt.ppo:TTPPO` and a `RemoteVecEnv` connected to the environment server
(`scripts/isaac_env_server.py`). The agent configuration comes from the server (`--agent-cfg` overrides it with a saved JSON / YAML, e.g. the `params/agent.yaml`
of a GPU reference run); only the algorithm class, its `tt_cfg`, the host-side device and the log writer are changed (`rsl_rl_tt/bridge/config.py`).

Device job: run ONLY through the wrapper, e.g. one chip, or all eight with `--mesh 2x4`:

    scripts/tt_run.sh --chips 16 --timeout 7200 --tag isaac -- python scripts/train_isaac.py --endpoint tcp://GPU_HOST:5555 --iterations 300
    scripts/tt_run.sh --timeout 7200 --tag isaac8 -- python scripts/train_isaac.py --endpoint tcp://GPU_HOST:5555 --mesh 2x4 --log-dir logs/isaac_cartpole_8chips

Writes `<log-dir>/metrics.csv` (every scalar the upstream logger emits, columns as in docs/porting/golden), `config.json` and the usual `model_<it>.pt` checkpoints, which
are upstream-format checkpoints (Isaac Lab's `play.py --checkpoint` loads them).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from rsl_rl_tt.bridge.client import RemoteVecEnv  # noqa: E402
from rsl_rl_tt.bridge.config import load_agent_cfg, tt_agent_cfg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True, help="ZeroMQ endpoint of the environment server, e.g. tcp://gpu-host:5555")
    ap.add_argument("--agent-cfg", default=None, help="saved agent configuration (JSON or YAML) instead of the one the server sends")
    ap.add_argument("--iterations", type=int, default=None, help="learning iterations (default: max_iterations of the agent configuration)")
    ap.add_argument("--mesh", default="1x1", help="mesh shape RxC of the chips of this job: 1x1, 1x2 (--chips 16,17), 2x4 (all eight)")
    ap.add_argument("--no-trace", action="store_true", help="eager path instead of the traced one (debugging)")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32", help="TT working activation/matmul dtype (float32 default, bfloat16 opt-in)")
    ap.add_argument("--device-rng", action="store_true", help="sample action noise on device (performance mode)")
    ap.add_argument("--log-dir", default=None, help="run directory (default logs/isaac/<timestamp>)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for the environment server's reply before reporting a hang")
    ap.add_argument("--threads", type=int, default=4, help="torch threads for the host-side work")
    ap.add_argument("--seed", type=int, default=None, help="override the seed of the agent configuration")
    ap.add_argument("--profile", action="store_true", help="enable TTPPO section timer (adds device syncs; writes profile.json)")
    ap.add_argument("--keep-server", action="store_true", help="do not ask the server to stop when training ends")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    env = RemoteVecEnv(args.endpoint, timeout_s=args.timeout)
    print(f"connected to {args.endpoint}: {env.num_envs} environments, {env.num_actions} actions, observation groups {env.obs_shapes}", flush=True)
    base = load_agent_cfg(args.agent_cfg) if args.agent_cfg else env.agent_cfg
    if base is None:
        raise SystemExit("the server did not send an agent configuration and --agent-cfg was not given")
    rows, cols = (int(v) for v in args.mesh.split("x"))
    extra_tt = {"dtype": args.dtype, "device_rng": args.device_rng} if (args.dtype != "float32" or args.device_rng) else None
    cfg = tt_agent_cfg(base, mesh_shape=(rows, cols), trace=not args.no_trace, extra_tt_cfg=extra_tt)
    if args.seed is not None:
        cfg["seed"] = args.seed
    torch.manual_seed(int(cfg.get("seed", 0)))
    log_dir = Path(args.log_dir or REPO / "logs" / "isaac" / time.strftime("%Y-%m-%d_%H-%M-%S"))
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "agent_cfg_used.json").write_text(json.dumps(cfg, indent=1, default=repr))

    runner = OnPolicyRunner(env, cfg, log_dir=str(log_dir), device="cpu")
    if args.profile and hasattr(runner.alg, "timer"):
        runner.alg.timer.enabled = True
    iterations = args.iterations if args.iterations is not None else int(cfg.get("max_iterations", 100))
    t0 = time.time()
    try:
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=bool(cfg.get("init_at_random_ep_len", True)))
    finally:
        wall = time.time() - t0
        s = env.stats
        steps = s.calls.get("step", 0)
        mean_rtt_ms = 1e3 * sum(s.step_rtt_s) / max(steps, 1)
        mean_env_ms = 1e3 * sum(s.env_step_s) / max(len(s.env_step_s), 1) if s.env_step_s else None
        mean_env_pure_ms = 1e3 * sum(s.env_pure_s) / max(len(s.env_pure_s), 1) if s.env_pure_s else None
        mean_bridge_ms = (mean_rtt_ms - mean_env_ms) if mean_env_ms is not None else None
        timing = {
            "iterations": iterations,
            "num_envs": env.num_envs,
            "num_steps_per_env": int(cfg["num_steps_per_env"]),
            "wall_s": wall,
            "ms_per_iter": 1e3 * wall / max(iterations, 1),
            "steps": steps,
            "mean_step_rtt_ms": mean_rtt_ms,
            "mean_env_step_ms": mean_env_ms,
            "mean_env_pure_ms": mean_env_pure_ms,
            "mean_bridge_ms": mean_bridge_ms,
            "sent_bytes": s.sent_bytes,
            "received_bytes": s.received_bytes,
            "profiled": bool(args.profile),
        }
        if args.profile and hasattr(runner.alg, "timer"):
            timing["tt_sections"] = runner.alg.timer.report()
        (log_dir / "timing.json").write_text(json.dumps(timing, indent=2))
        extra = f" (env {mean_env_ms:.2f} ms, pure {mean_env_pure_ms:.2f} ms, bridge {mean_bridge_ms:.2f} ms)" if mean_env_ms is not None else ""
        print(f"{iterations} iterations in {wall:.1f} s ({timing['ms_per_iter']:.1f} ms/iter); bridge: {steps} steps, mean round trip {mean_rtt_ms:.2f} ms{extra}, "
              f"{s.sent_bytes / 1e6:.0f} MB sent, {s.received_bytes / 1e6:.0f} MB received", flush=True)
        if hasattr(runner.alg, "release_traces"):
            runner.alg.release_traces()
        if not args.keep_server:
            env.close()


if __name__ == "__main__":
    main()
