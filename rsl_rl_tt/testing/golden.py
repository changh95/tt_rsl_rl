# SPDX-License-Identifier: BSD-3-Clause
"""Access to the committed golden baselines (docs/porting/golden) and the Phase 4 acceptance rule derived from them."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "docs" / "porting" / "golden"
FINAL_WINDOW = 10  # must equal scripts/train_reference.py


def load_summary(golden_dir: Path = GOLDEN_DIR) -> dict:
    return json.loads((golden_dir / "summary.json").read_text())


def load_curve(env_name: str, seed: int, golden_dir: Path = GOLDEN_DIR) -> list[dict[str, float | None]]:
    with open(golden_dir / env_name / f"seed{seed}.csv") as f:
        return [{k: (float(v) if v != "" else None) for k, v in row.items()} for row in csv.DictReader(f)]


def reward_col(row: dict) -> str:
    """v6.1.0 logs `Training/mean_reward`; committed v5.5.2 baselines used `Train/mean_reward`."""
    return "Training/mean_reward" if "Training/mean_reward" in row else "Train/mean_reward"


def final_reward(rows: list[dict]) -> float:
    if not rows:
        return float("nan")
    col = reward_col(rows[-1])
    vals = [r[col] for r in rows[-FINAL_WINDOW:] if r.get(col) is not None]
    return statistics.mean(vals)


def phase4_threshold(env_name: str, golden_dir: Path = GOLDEN_DIR) -> float:
    """BRIEF Phase 4 initial criterion: TT final mean reward >= reference mean - max(std over reference seeds, 5 % of |mean|)."""
    env = load_summary(golden_dir)["envs"][env_name]
    return env["final_reward_mean"] - max(env["final_reward_std"], 0.05 * abs(env["final_reward_mean"]))


def tt_run_passes(env_name: str, tt_final_rewards: list[float], golden_dir: Path = GOLDEN_DIR) -> bool:
    """Apply the Phase 4 criterion to the final rewards of the TT seeds (their mean is compared); NaN/Inf fail."""
    if not tt_final_rewards or any(not math.isfinite(x) for x in tt_final_rewards):
        return False
    return statistics.mean(tt_final_rewards) >= phase4_threshold(env_name, golden_dir)


TT_RUNS_DIR = GOLDEN_DIR.parent / "tt_runs"


def load_tt_curve(env_name: str, seed: int, tt_dir: Path = TT_RUNS_DIR) -> list[dict[str, float | None]]:
    return load_curve(env_name, seed, tt_dir)


def tt_vs_golden(env_name: str, seeds=(0, 1, 2), tt_dir: Path = TT_RUNS_DIR, golden_dir: Path = GOLDEN_DIR) -> dict:
    """The Phase 4 end-to-end criterion for one env: TT final reward (mean over seeds) >= reference mean - max(reference seed std, 5 % |mean|), no NaN/Inf."""
    finals, finite = [], True
    for seed in seeds:
        rows = load_curve(env_name, seed, tt_dir)
        finite &= all(v is None or math.isfinite(v) for r in rows for v in r.values())
        finals.append(final_reward(rows))
    ref = load_summary(golden_dir)["envs"][env_name]
    thr = phase4_threshold(env_name, golden_dir)
    mean = statistics.mean(finals)
    return {"tt_final_rewards": finals, "tt_mean": mean, "reference_mean": ref["final_reward_mean"], "reference_std": ref["final_reward_std"], "threshold": thr, "all_finite": bool(finite), "passes": bool(finite and mean >= thr)}
