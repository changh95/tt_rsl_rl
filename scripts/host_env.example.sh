# shellcheck shell=bash
# SPDX-License-Identifier: BSD-3-Clause
#
# host_env.example.sh -- template for per-host Tenstorrent device configuration (BRIEF 4-b, Phase 0-b).
#
# Copy to `scripts/host_env.local.sh` (git-ignored; never commit machine-specific BDFs/node IDs to the public repo)
# and fill in ONLY the devices allowed for this project on this host. Verify each node -> BDF mapping via read-only
# sysfs (`basename "$(realpath /sys/class/tenstorrent/tenstorrent!N/device)"`) without opening any device.
#
# Example A -- Single-chip desktop (e.g. Blackhole p150a):
#   export TT_HOST_NAME="desktop-p150a"
#   export TT_TRAY_ID=0
#   export TT_TRAY_NODE_BDFS="0=0000:XX:00.0"
#   export TT_ALLOWED_DEV_NODES="/dev/tenstorrent/0"
#   export TT_DEFAULT_CHIPS="0"
#   export TT_MAX_MESH_SHAPE="1x1"
#
# Example B -- Multi-chip workstation (e.g. QuietBox2, 4 chips):
#   export TT_HOST_NAME="quietbox2"
#   export TT_TRAY_ID=0
#   export TT_TRAY_NODE_BDFS="0=0000:XX:00.0 1=0000:YY:00.0 2=0000:ZZ:00.0 3=0000:WW:00.0"
#   export TT_ALLOWED_DEV_NODES="/dev/tenstorrent/0 /dev/tenstorrent/1 /dev/tenstorrent/2 /dev/tenstorrent/3"
#   export TT_DEFAULT_CHIPS="0 1 2 3"
#   export TT_MAX_MESH_SHAPE="1x4"
#
# Example C -- Dedicated 8-chip tray on a shared Galaxy host:
#   export TT_HOST_NAME="galaxy-tray3"
#   export TT_TRAY_ID=3
#   export TT_TRAY_NODE_BDFS="16=0000:c1:00.0 17=0000:c2:00.0 ... 23=0000:c8:00.0"
#   export TT_ALLOWED_DEV_NODES="/dev/tenstorrent/16 ... /dev/tenstorrent/23"
#   export TT_DEFAULT_CHIPS="16 17 18 19 20 21 22 23"
#   export TT_MAX_MESH_SHAPE="2x4"
