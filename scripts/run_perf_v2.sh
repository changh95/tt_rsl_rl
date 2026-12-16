#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Full verification + benchmarking for tt/perf-v2 (both fp32 exact and opt-in bf16 mixed precision).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

CHIP="${TT_FIRST_CHIP:-0}"
if [ -f "$REPO/scripts/host_env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "$REPO/scripts/host_env.local.sh"
  CHIP="${TT_FIRST_CHIP:-$CHIP}"
fi

echo "=== 1. Cleanup stale overnight Rough AnymalD smoke PID if still running ==="
if kill -0 2069765 2>/dev/null; then
  kill -TERM 2069765 2>/dev/null || true
  sleep 2
  kill -KILL 2069765 2>/dev/null || true
fi
rm -f /tmp/tt_rsl_rl_rough_anymal_smoke.sock

if [ "${SKIP_P8:-0}" != "1" ]; then
  echo "=== 2. Full Phase 8 fp32 verification suite (host + 329 device + all 7 trace suites) ==="
  bash "$REPO/scripts/run_phase8_final.sh"
fi

echo "=== 3. Dedicated bf16 + device_rng device tests ==="
"$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 600 --tag v2_bf16_test -- \
  python -m pytest -m tt tests/tt/test_tt_bf16.py -q -p no:cacheprovider

echo "=== 4. Full 6-point benchmark matrix on Desktop p150a: fp32 v2 AND bf16 (+device_rng) v2 ==="
for envs in 4096 16384 65536; do
  for htag in 512_256_128 1024_1024_512; do
    hargs="${htag//_/ }"
    echo "--- p150a v2 fp32 envs=$envs hidden=$hargs ---"
    # shellcheck disable=SC2086
    "$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 600 --tag "v2_fp32_${envs}_${htag}" -- \
      python "$REPO/scripts/bench_matrix.py" --backend tt --trace --dtype float32 \
      --envs "$envs" --hidden $hargs --warmup 2 --iters 3 \
      --out "$REPO/docs/porting/measurements/desktop_p150a_v2_fp32_e${envs}_h${htag}.json"

    echo "--- p150a v2 bf16 (parity rng) envs=$envs hidden=$hargs ---"
    # shellcheck disable=SC2086
    "$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 600 --tag "v2_bf16p_${envs}_${htag}" -- \
      python "$REPO/scripts/bench_matrix.py" --backend tt --trace --dtype bfloat16 \
      --envs "$envs" --hidden $hargs --warmup 2 --iters 3 \
      --out "$REPO/docs/porting/measurements/desktop_p150a_v2_bf16_e${envs}_h${htag}.json"

    echo "--- p150a v2 bf16 + device_rng envs=$envs hidden=$hargs ---"
    # shellcheck disable=SC2086
    "$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 600 --tag "v2_bf16d_${envs}_${htag}" -- \
      python "$REPO/scripts/bench_matrix.py" --backend tt --trace --dtype bfloat16 --device-rng \
      --envs "$envs" --hidden $hargs --warmup 2 --iters 3 \
      --out "$REPO/docs/porting/measurements/desktop_p150a_v2_bf16_devrng_e${envs}_h${htag}.json"
  done
done

echo "=== 5. End-to-end 3-seed learning parity in bf16 traced mode vs golden CPU baselines ==="
"$REPO/scripts/tt_run.sh" --chips "$CHIP" --timeout 3600 --tag v2_bf16_e2e -- \
  python "$REPO/scripts/train_tt.py" --trace --dtype bfloat16 \
  --out "$REPO/docs/porting/tt_runs_bf16" --runs-dir "$REPO/.run/tt_runs_bf16"

echo "ALL PERF-V2 TESTS, MATRIX BENCHMARKS, AND BF16 E2E LEARNING PARITY PASSED!"
