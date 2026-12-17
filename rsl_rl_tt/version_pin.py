# SPDX-License-Identifier: BSD-3-Clause
"""Single source of truth for the pinned upstream version (BRIEF 3.1). Bump together with the `rsl_rl/` directory."""

RSL_RL_TAG = "v6.1.0"  # bumped from v5.5.2 for Phase 8.7 SAC / OffPolicyRunner (DECISIONS.md C-2)
RSL_RL_LIB_VERSION = RSL_RL_TAG.lstrip("v")
