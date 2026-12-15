#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Run Phase 7 real Isaac Lab validation (AnymalD 3 seeds + G1 1 seed, GPU ref vs TT p150a, play.py replay + eval)
# AND RTX 5090 CUDA benchmark matrix on the exact Phase 5 NullEnv shapes.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

IL="${ISAACLAB_DIR:-$REPO/.run/IsaacLab}"
IL_PY="$IL/.venv/bin/python"
TT_PY="$REPO/.venv/bin/python"
CHIP="${TT_FIRST_CHIP:-0}"
if [ -f "$REPO/scripts/host_env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "$REPO/scripts/host_env.local.sh"
  CHIP="${TT_FIRST_CHIP:-$CHIP}"
fi

mkdir -p "$REPO/docs/porting/isaac_phase7" "$REPO/docs/porting/measurements"

run_gpu_task() {
  local task="$1" exp_name="$2" out_dir="$3" iters="$4" seed="$5"
  mkdir -p "$out_dir/gpu"
  echo "=== [GPU] $task seed=$seed iters=$iters ==="
  local t0 t1 wall
  t0=$(date +%s.%N)
  (cd "$out_dir/gpu" && "$IL_PY" "$IL/scripts/reinforcement_learning/train.py" \
    --task "$task" --num_envs 4096 --max_iterations "$iters" --seed "$seed" --run_timestamp "seed${seed}") \
    > "$out_dir/gpu/seed${seed}.log" 2>&1
  t1=$(date +%s.%N)
  wall=$("$TT_PY" -c "print(f'{$t1 - $t0:.2f}')")
  local train_t
  train_t=$(grep -oE "Training time: [0-9.]+ seconds" "$out_dir/gpu/seed${seed}.log" | tail -n 1 || true)
  echo "  [GPU] $task seed=$seed wall=${wall}s ($train_t)"
  "$IL_PY" "$REPO/scripts/tb_to_csv.py" "$out_dir/gpu/logs/rsl_rl/${exp_name}/seed${seed}" --out "$out_dir/gpu/seed${seed}.csv"
}

run_tt_task() {
  local task="$1" tag="$2" out_dir="$3" iters="$4" seed="$5" extra_flag="${6:-}"
  mkdir -p "$out_dir/tt"
  local run_label="seed${seed}"
  if [ -n "$extra_flag" ]; then run_label="profile"; fi
  echo "=== [TT] $task $run_label iters=$iters ==="
  local sock="/tmp/tt_rsl_rl_${tag}_${run_label}.sock"
  rm -f "$sock"
  "$IL_PY" "$REPO/scripts/isaac_env_server.py" --task "$task" --num_envs 4096 --seed "$seed" --endpoint "ipc://${sock}" \
    > "$out_dir/tt/server_${run_label}.log" 2>&1 &
  local srv_pid=$!
  for _ in $(seq 120); do
    [ -S "$sock" ] && break
    kill -0 "$srv_pid" 2>/dev/null || break
    sleep 1
  done
  if ! kill -0 "$srv_pid" 2>/dev/null; then
    echo "SERVER DIED for $task $run_label:"
    tail -n 30 "$out_dir/tt/server_${run_label}.log"
    exit 1
  fi
  # shellcheck disable=SC2086
  "$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 3600 --tag "p7_${tag}_${run_label}" -- \
    python "$REPO/scripts/train_isaac.py" --endpoint "ipc://${sock}" --iterations "$iters" --seed "$seed" \
    --log-dir "$out_dir/tt/${run_label}" $extra_flag
  wait "$srv_pid"
}

replay_and_eval() {
  local task="$1" ckpt="$2" out_dir="$3" steps="$4"
  echo "=== [PLAY+EVAL] $task ckpt=$ckpt ==="
  set +e
  timeout --signal=INT 25 "$IL_PY" "$IL/scripts/reinforcement_learning/play.py" \
    --task "$task" --num_envs 32 --checkpoint "$ckpt" > "$out_dir/tt/play.log" 2>&1
  local rc=$?
  set -e
  echo "  play.py rc=$rc"
  ls -la "$(dirname "$ckpt")/exported/" || true
  "$IL_PY" - "$task" "$ckpt" "$steps" <<'PY'
import argparse, contextlib, sys, warp as wp
wp.config.enable_backward = False
import torch, isaaclab_tasks
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, check_rsl_rl_version
from isaaclab_rl.entrypoints.common import create_isaaclab_env, close_env, add_frontend_args

task, ckpt, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.argv = [sys.argv[0]]  # keep positional args out of Hydra's override parser
ap = argparse.ArgumentParser(); add_frontend_args(ap); add_launcher_args(ap)
args = ap.parse_args([])
ec, ac = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True)
ec.scene.num_envs = 256
with launch_simulation(ec, args), contextlib.ExitStack() as cleanup:
    ac = handle_deprecated_rsl_rl_cfg(ac, check_rsl_rl_version())
    env = create_isaaclab_env(task, ec, args, convert_marl_to_single_agent=False)
    cleanup.callback(lambda: close_env(env))
    env = RslRlVecEnvWrapper(env, clip_actions=ac.clip_actions)
    runner = create_rsl_rl_runner(env, ac)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    obs = env.get_observations()
    ep_rew = torch.zeros(256, device=env.unwrapped.device)
    ep_len = torch.zeros(256, device=env.unwrapped.device)
    done_rews, done_lens, terms, timeouts = [], [], 0, 0
    with torch.inference_mode():
        for _ in range(steps):
            obs, rew, dones, extras = env.step(policy(obs))
            ep_rew += rew
            ep_len += 1
            if dones.any():
                m = dones > 0
                done_rews.extend(ep_rew[m].cpu().tolist())
                done_lens.extend(ep_len[m].cpu().tolist())
                to = extras.get("time_outs")
                if to is not None:
                    timeouts += int((m & to.bool()).sum())
                    terms += int((m & ~to.bool()).sum())
                ep_rew[m] = 0
                ep_len[m] = 0
    n = len(done_rews)
    if n:
        print(f"  [EVAL] {task}: {n} episodes, mean_rew={sum(done_rews)/n:.3f}, mean_len={sum(done_lens)/n:.1f}, timeouts={timeouts}, falls/terms={terms}")
    else:
        print(f"  [EVAL] {task}: 0 completed episodes in {steps} steps, ongoing mean_rew={ep_rew.mean().item():.3f}, mean_len={ep_len.mean().item():.1f}")
PY
}

# --- 1. RTX 5090 CUDA NullEnv benchmark matrix (fast, ~2 min; skip existing JSONs) ---
echo "================================================================"
echo "STEP 1: RTX 5090 CUDA NullEnv benchmark matrix"
echo "================================================================"
for mode in fp32 tf32 bf16amp; do
  flags=""
  [ "$mode" = "tf32" ] && flags="--tf32"
  [ "$mode" = "bf16amp" ] && flags="--tf32 --bf16-amp"
  for envs in 4096 16384 65536; do
    for htag in 512_256_128 1024_1024_512; do
      hargs="${htag//_/ }"
      out_json="$REPO/docs/porting/measurements/desktop_rtx5090_${mode}_e${envs}_h${htag}.json"
      if [ -f "$out_json" ]; then
        echo "--- RTX 5090 $mode envs=$envs hidden=$hargs (cached) ---"
        continue
      fi
      echo "--- RTX 5090 $mode envs=$envs hidden=$hargs ---"
      # shellcheck disable=SC2086
      "$IL_PY" "$REPO/scripts/bench_matrix.py" --backend cuda --envs "$envs" --hidden $hargs \
        --warmup 2 --iters 5 $flags --out "$out_json"
    done
  done
done

# --- 2. Isaac-Velocity-Flat-AnymalD (3 seeds GPU vs 3 seeds TT + profile + play.py) ---
echo "================================================================"
echo "STEP 2: Isaac-Velocity-Flat-AnymalD (4096 envs, 300 iters, 3 seeds)"
echo "================================================================"
AD="$REPO/.run/phase7/anymal_d"
for s in 0 1 2; do
  [ -f "$AD/gpu/seed${s}.csv" ] || run_gpu_task "Isaac-Velocity-Flat-AnymalD" "anymal_d_flat" "$AD" 300 "$s"
done
for s in 0 1 2; do
  [ -f "$AD/tt/seed${s}/metrics.csv" ] || run_tt_task "Isaac-Velocity-Flat-AnymalD" "ad" "$AD" 300 "$s"
done
[ -f "$AD/tt/profile/timing.json" ] || run_tt_task "Isaac-Velocity-Flat-AnymalD" "ad" "$AD" 20 0 "--profile"
"$TT_PY" "$REPO/scripts/compare_curves.py" \
  --ref "$AD/gpu/seed0.csv" "$AD/gpu/seed1.csv" "$AD/gpu/seed2.csv" \
  --tt "$AD/tt/seed0/metrics.csv" "$AD/tt/seed1/metrics.csv" "$AD/tt/seed2/metrics.csv" \
  --title "Isaac-Velocity-Flat-AnymalD (4096 envs, Newton): Blackhole p150a TT vs RTX 5090 GPU" \
  --out "$REPO/docs/porting/isaac_phase7/anymal_d"
replay_and_eval "Isaac-Velocity-Flat-AnymalD" "$AD/tt/seed0/model_299.pt" "$AD" 1020

# --- 3. Isaac-Velocity-Flat-G1 (1 seed GPU vs 1 seed TT + profile + play.py) ---
echo "================================================================"
echo "STEP 3: Isaac-Velocity-Flat-G1 (4096 envs, 1500 iters, seed 0)"
echo "================================================================"
G1="$REPO/.run/phase7/g1"
[ -f "$G1/gpu/seed0.csv" ] || run_gpu_task "Isaac-Velocity-Flat-G1" "g1_flat" "$G1" 1500 0
[ -f "$G1/tt/seed0/metrics.csv" ] || run_tt_task "Isaac-Velocity-Flat-G1" "g1" "$G1" 1500 0
[ -f "$G1/tt/profile/timing.json" ] || run_tt_task "Isaac-Velocity-Flat-G1" "g1" "$G1" 20 0 "--profile"
"$TT_PY" "$REPO/scripts/compare_curves.py" \
  --ref "$G1/gpu/seed0.csv" \
  --tt "$G1/tt/seed0/metrics.csv" \
  --title "Isaac-Velocity-Flat-G1 (4096 envs, Newton): Blackhole p150a TT vs RTX 5090 GPU" \
  --out "$REPO/docs/porting/isaac_phase7/g1" || echo "NOTE: G1 1-seed compare exited non-zero (check g1.json)"
replay_and_eval "Isaac-Velocity-Flat-G1" "$G1/tt/seed0/model_1499.pt" "$G1" 1020

echo "ALL PHASE 7 ISAAC LAB + RTX 5090 BENCHMARKS COMPLETED SUCCESSFULLY!"
