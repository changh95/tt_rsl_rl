#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# One-command launcher: parallel ANYmal-D stair-climbing & rough-terrain RL training.
#   - Simulation (128 / 1024 / 4096 robots + height scanner + optional live 3D viewer): NVIDIA GPU (Isaac Lab 3.0)
#   - PPO training (inference, rollout storage, GAE, backprop, Adam): Tenstorrent Blackhole (rsl_rl_tt)
#
# Examples:
#   examples/anymal_stairs/run.sh --envs 1024 --iterations 1500 --stairs-only
#   examples/anymal_stairs/run.sh --envs 128 --iterations 1500 --stairs-only --viz newton   # live 3D viewer while training!
#   examples/anymal_stairs/run.sh --envs 1024 --iterations 1500 --dtype float32            # exact fp32 mode
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

ENVS=1024
ITERATIONS=1500
DTYPE="bfloat16"
DEVICE_RNG=1
PHYSICS="newton_mjwarp"
VIZ="none"
STAIRS_ONLY=0
SEED=0
OUT="$REPO/.run/examples/anymal_stairs"
ISAACLAB_DIR="${ISAACLAB_DIR:-$REPO/.run/IsaacLab}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --envs) ENVS="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --parity-rng) DEVICE_RNG=0; shift ;;
    --physics) PHYSICS="$2"; shift 2 ;;
    --viz) VIZ="$2"; shift 2 ;;
    --stairs-only) STAIRS_ONLY=1; shift ;;
    --seed) SEED="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

IL_PY="$ISAACLAB_DIR/.venv/bin/python"
if [ ! -x "$IL_PY" ]; then
  echo "Isaac Lab venv not found at $IL_PY (set ISAACLAB_DIR or install Isaac Lab v3.0.0)" >&2
  exit 1
fi

CHIP="${TT_FIRST_CHIP:-0}"
if [ -f "$REPO/scripts/host_env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "$REPO/scripts/host_env.local.sh"
  CHIP="${TT_FIRST_CHIP:-$CHIP}"
fi

mkdir -p "$OUT"
SOCK="/tmp/tt_rsl_rl_anymal_stairs_$$.sock"
rm -f "$SOCK"

SRV_ARGS=(--task Isaac-Velocity-Rough-AnymalD --num_envs "$ENVS" --seed "$SEED" --endpoint "ipc://${SOCK}")
if [ "$STAIRS_ONLY" -eq 1 ]; then
  SRV_ARGS+=(--stairs-only)
fi
if [ "$VIZ" != "none" ]; then
  SRV_ARGS+=(--viz "$VIZ")
fi
SRV_ARGS+=("physics=${PHYSICS}")

SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  rm -f "$SOCK"
}
trap cleanup EXIT INT TERM

echo "[anymal_stairs] Starting Isaac Lab server ($ENVS robots, physics=$PHYSICS, viz=$VIZ, stairs_only=$STAIRS_ONLY) on GPU..."
PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES "$IL_PY" "$REPO/scripts/isaac_env_server.py" "${SRV_ARGS[@]}" \
  > "$OUT/server.log" 2>&1 &
SRV_PID=$!

ready=0
for _ in $(seq 240); do
  if [ -S "$SOCK" ]; then ready=1; break; fi
  kill -0 "$SRV_PID" 2>/dev/null || break
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "[anymal_stairs] Server failed to start. Last 30 lines of $OUT/server.log:" >&2
  tail -n 30 "$OUT/server.log" >&2
  exit 1
fi

TRAIN_ARGS=(--endpoint "ipc://${SOCK}" --iterations "$ITERATIONS" --seed "$SEED" --dtype "$DTYPE" --log-dir "$OUT")
if [ "$DEVICE_RNG" -eq 1 ]; then
  TRAIN_ARGS+=(--device-rng)
fi

echo "[anymal_stairs] Training PPO on Blackhole chip $CHIP (dtype=$DTYPE, device_rng=$DEVICE_RNG, iters=$ITERATIONS)..."
"$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 14400 --tag anymal_stairs -- \
  python "$REPO/scripts/train_isaac.py" "${TRAIN_ARGS[@]}"

wait "$SRV_PID" || true
SRV_PID=""
echo "[anymal_stairs] Done! Checkpoints & metrics saved under: $OUT"
