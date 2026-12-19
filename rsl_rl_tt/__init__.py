# SPDX-License-Identifier: BSD-3-Clause
"""TTNN (Tenstorrent Blackhole) training backend for rsl_rl, plugged into the unmodified upstream `rsl_rl` package.

All heavy imports (including `ttnn`) stay lazy so importing `rsl_rl_tt` on a host without a device never opens hardware
or pulls in TTNN until an algorithm or mesh is explicitly constructed.
"""

from __future__ import annotations

import importlib

__version__ = "1.0.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TTPPO": ("rsl_rl_tt.ppo", "TTPPO"),
    "TTDistillation": ("rsl_rl_tt.distillation", "TTDistillation"),
    "TTSAC": ("rsl_rl_tt.sac", "TTSAC"),
    "open_tray_mesh": ("rsl_rl_tt.device", "open_tray_mesh"),
    "tt_agent_cfg": ("rsl_rl_tt.bridge.config", "tt_agent_cfg"),
    "RemoteVecEnv": ("rsl_rl_tt.bridge.client", "RemoteVecEnv"),
    "serve": ("rsl_rl_tt.bridge.server", "serve"),
}

__all__ = ["__version__", *_LAZY_EXPORTS]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
