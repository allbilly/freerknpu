#!/usr/bin/env bash
# Nested CI scripts inherit the same locked descriptor.
if grep -aq 'rockchip,rk3588' /proc/device-tree/compatible 2>/dev/null; then
    lock=/run/lock/freerknpu-board
    mkdir -p "$lock" || exit 1
    if [[ ! /proc/self/fd/9 -ef $lock ]]; then
        exec 9< "$lock" || exit 1
    fi
    flock -w 1800 9 || { echo "Timed out waiting for $lock" >&2; exit 1; }
fi
