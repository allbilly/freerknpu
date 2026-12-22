#!/usr/bin/env bash
# Validate FreeRKNPU on RK3588.
#
# Usage: scripts/ci_hardware.sh [--driver auto|rknpu|rocket] [--save-baseline]
#
# Without --driver, auto selects the first driver whose CTest case passed:
# rknpu, then rocket.
#
# Exit codes: 0 passed, 1 failed, 77 hardware or driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
source scripts/board_lock.sh

driver=auto
save=0
build_dir=.ci/build

note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case $1 in
        --driver) driver=${2:?}; shift 2 ;;
        --save-baseline) save=1; shift ;;
        *) die "expected --driver or --save-baseline" ;;
    esac
done

case $driver in
    auto|rknpu|rocket) ;;
    *) die "driver must be auto, rknpu or rocket" ;;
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

require_rk3588 || exit 77

# Correctness does not need pinned clocks. ci_perf.sh checks them before the
# performance gate.
# ci_build.sh runs the api, c-api, rknpu and rocket CTest cases.
scripts/ci_build.sh || exit 1

if [ "$driver" = auto ]; then
    for candidate in rknpu rocket; do
        if grep -qE "Test #[0-9]+: $candidate .*Passed" "$build_dir/test.log"; then
            driver=$candidate
            break
        fi
    done
    if [ "$driver" = auto ]; then
        note "[?] no driver passed CTest; hardware not verified"
        exit 77
    fi
    note "[i] auto-detected driver: $driver"
else
    grep -qE "Test #[0-9]+: $driver .*Passed" "$build_dir/test.log" || {
        note "[?] $driver did not pass CTest; hardware not verified"
        exit 77
    }
fi

perf_args=(--build-dir "$build_dir" --driver "$driver")
[ "$save" = 1 ] && perf_args+=(--save-baseline)
scripts/ci_perf.sh "${perf_args[@]}" || exit $?
note "  [ok] Hardware validation complete: $driver"
