#!/usr/bin/env bash
# Validate FreeRKNPU on RK3588.
#
# Usage: scripts/ci_hardware.sh [--driver rknpu|rocket] [--save-baseline]
#
# Exit codes: 0 passed, 1 failed, 77 hardware or driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

driver=rknpu
save=0
build_dir=.ci/build

note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { printf '\n[hw] %s\n' "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        --driver) driver=${2:?}; shift 2 ;;
        --save-baseline) save=1; shift ;;
        *) die "expected --driver or --save-baseline" ;;
    esac
done

case $driver in
    rknpu|rocket) ;;
    *) die "driver must be rknpu or rocket" ;;
esac

require_rk3588() {
    local compatible
    compatible=$(tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null) || compatible=
    case $compatible in
        *rockchip,rk3588*) return 0 ;;
    esac
    note "[?] RK3588 not detected; hardware validation unavailable."
    return 77
}

clocks_ensure() {
    step "clocks"
    if scripts/clock_check.sh; then
        note "  [ok] Clock configuration verified."
        return 0
    fi
    note "  [!] Run sudo scripts/clock_pin.sh before the hardware checks."
    return 1
}

require_rk3588 || exit 77

clocks_ensure || exit 1
# ci_build.sh runs the api, c-api, rknpu and rocket CTest cases.
scripts/ci_build.sh || exit 1

perf_args=(--build-dir "$build_dir" --driver "$driver")
[ "$save" = 1 ] && perf_args+=(--save-baseline)
scripts/ci_perf.sh "${perf_args[@]}" || exit $?
note "  [ok] Hardware validation complete: $driver"
