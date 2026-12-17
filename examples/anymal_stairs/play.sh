#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Replay or record an MP4 video of a Blackhole-trained ANYmal-D rough-terrain / stairs checkpoint in official Isaac Lab 3.0.
#
# Examples:
#   examples/anymal_stairs/play.sh --checkpoint .run/examples/anymal_stairs/model_1499.pt --envs 64 --viz newton
#   examples/anymal_stairs/play.sh --checkpoint .run/examples/anymal_stairs/model_1499.pt --envs 64 --video --video-length 400
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$REPO/.run/IsaacLab}"
IL_PY="$ISAACLAB_DIR/.venv/bin/python"

CKPT=""
ENVS=64
VIZ=""
VIDEO=0
VIDEO_LENGTH=400
PHYSICS="newton_mjwarp"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CKPT="$2"; shift 2 ;;
    --envs) ENVS="$2"; shift 2 ;;
    --viz) VIZ="$2"; shift 2 ;;
    --video) VIDEO=1; shift ;;
    --video-length) VIDEO_LENGTH="$2"; shift 2 ;;
    --physics) PHYSICS="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$CKPT" ]; then
  echo "error: --checkpoint PATH is required" >&2
  exit 2
fi
CKPT="$(readlink -f "$CKPT")"

ARGS=(
  "$ISAACLAB_DIR/scripts/reinforcement_learning/play.py"
  --task Isaac-Velocity-Rough-AnymalD
  --num_envs "$ENVS"
  --checkpoint "$CKPT"
  "physics=${PHYSICS}"
)
if [ -n "$VIZ" ]; then
  ARGS+=(--viz "$VIZ")
fi
if [ "$VIDEO" -eq 1 ]; then
  ARGS+=(--video --video_length "$VIDEO_LENGTH")
fi

OMNI_KIT_ACCEPT_EULA=YES exec "$IL_PY" "${ARGS[@]}"
