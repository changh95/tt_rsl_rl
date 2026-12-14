# shellcheck shell=bash
# SPDX-License-Identifier: BSD-3-Clause
#
# tray_env.sh -- the ONLY place that sets device-selection environment variables (BRIEF 2-2, Phase 0 / 0-b).
#
#   * SOURCE it (scripts/tt_run.sh does); never execute it. rsl_rl_tt/device.py re-evaluates this file in a clean
#     sub-shell and refuses to open anything if the live environment differs from it.
#   * OWNER-CONTROLLED: do not edit without the owner's approval (permissions.deny + tray_guard hook enforce this).
#   * Host-specific device allow-list (TT_TRAY_ID, TT_TRAY_NODE_BDFS, TT_ALLOWED_DEV_NODES, TT_DEFAULT_CHIPS) lives
#     in the git-ignored `scripts/host_env.local.sh` (see `scripts/host_env.example.sh`). Fails closed if absent.
#
# Why BDF tokens: an integer in TT_VISIBLE_DEVICES is NOT a /dev/tenstorrent/N number; it is an index into the nodes sorted by
# PCI BDF (see docs/porting/TTNN_OP_SURVEY.md item 11). Full BDFs select exactly one chip and a typo fails closed.
# device.py re-verifies every node -> BDF mapping via read-only sysfs on every open.

_tray_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TT_RSL_RL_ROOT="$(cd "$_tray_env_dir/.." && pwd)"

_host_cfg="${TT_HOST_CONFIG:-$_tray_env_dir/host_env.local.sh}"
if [ ! -r "$_host_cfg" ]; then
    echo "tray_env: host config '$_host_cfg' not found (copy scripts/host_env.example.sh to scripts/host_env.local.sh); refusing" >&2
    return 1 2>/dev/null || exit 1
fi
# shellcheck source=/dev/null
. "$_host_cfg"
unset _host_cfg TT_HOST_CONFIG

if [ -z "${TT_TRAY_ID+x}" ] || [ -z "${TT_TRAY_NODE_BDFS:-}" ] || [ -z "${TT_ALLOWED_DEV_NODES:-}" ]; then
    echo "tray_env: host config must set TT_TRAY_ID, TT_TRAY_NODE_BDFS and TT_ALLOWED_DEV_NODES; refusing" >&2
    return 1 2>/dev/null || exit 1
fi

_all_nodes=""
_first_chip=""
for _pair in $TT_TRAY_NODE_BDFS; do
    _n="${_pair%%=*}"
    _all_nodes="${_all_nodes:+$_all_nodes }$_n"
    if [ -z "$_first_chip" ]; then _first_chip="$_n"; fi
done
export TT_FIRST_CHIP="$_first_chip"
_default_chips="${TT_DEFAULT_CHIPS:-$_all_nodes}"

# Which of this host's allowed chips this run may use (space/comma separated /dev node numbers). Default: all allowed chips.
# tt_run.sh --chips <id>[,<id>...] selects a subset; anything outside TT_TRAY_NODE_BDFS is rejected.
_chips="${TT_TRAY_CHIPS-$_default_chips}"   # '-' (not ':-'): an explicitly EMPTY selection must be refused, not widened
_chips="${_chips//,/ }"
_visible=""
_seen=" "
for _c in $_chips; do
    _bdf=""
    for _pair in $TT_TRAY_NODE_BDFS; do
        if [ "${_pair%%=*}" = "$_c" ]; then _bdf="${_pair#*=}"; fi
    done
    if [ -z "$_bdf" ]; then
        echo "tray_env: chip '$_c' is not one of the tray-$TT_TRAY_ID allowed nodes ($_all_nodes); refusing" >&2
        return 1 2>/dev/null || exit 1
    fi
    case "$_seen" in *" $_c "*) continue ;; esac
    _seen="$_seen$_c "
    _visible="${_visible:+$_visible,}$_bdf"
done
if [ -z "$_visible" ]; then
    echo "tray_env: no chips selected; refusing (an empty TT_VISIBLE_DEVICES would be ambiguous)" >&2
    return 1 2>/dev/null || exit 1
fi
export TT_TRAY_CHIPS="${_seen# }"
export TT_TRAY_CHIPS="${TT_TRAY_CHIPS% }"
export TT_VISIBLE_DEVICES="$_visible"
unset _chips _visible _seen _c _bdf _pair _n _all_nodes _first_chip _default_chips

# These must stay unset: the single-process, single-tray path relies on metal's auto-discovery over the visible chips.
# TT_METAL_VISIBLE_DEVICES has no effect in this tt-metal version (dead variable) and would only mislead.
unset TT_MESH_ID TT_MESH_HOST_RANK TT_MESH_GRAPH_DESC_PATH TT_METAL_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH

# One lock per tray, shared by every clone of this project (chips are exclusive per process; BRIEF 2-3).
export TT_TRAY_LOCK_FILE="/tmp/tt_rsl_rl_tray${TT_TRAY_ID}.lock"

# Dedicated Python environment (BRIEF 2-7): packages are installed only here.
export PYTHON_ENV="$TT_RSL_RL_ROOT/.venv"
export VIRTUAL_ENV="$PYTHON_ENV"
export PATH="$PYTHON_ENV/bin:$PATH"

# Software-side env (how `import ttnn` is provided, private caches). Not device selection; may change without touching the above.
if [ -f "$_tray_env_dir/ttnn_env.sh" ]; then
    # shellcheck source=scripts/ttnn_env.sh
    . "$_tray_env_dir/ttnn_env.sh"
fi
unset _tray_env_dir
