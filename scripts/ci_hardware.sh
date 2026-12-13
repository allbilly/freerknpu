#!/usr/bin/env bash
# Validate FreeRKNPU on RK3588.
#
# Usage: scripts/ci_hardware.sh [rknpu|rocket] [--save-baseline] [--bypass-clock-check]
#
# Environment:
#   FREERKNPU_SKIP_CLOCKS=1          bypass clock verification failures
#   FREERKNPU_CI_REQUIRE_ROCKET=1    fail if Rocket is unavailable
#   FREERKNPU_JOBS=2                 parallel build jobs
#   FREERKNPU_PERF_TOLERANCE=10      allowed latency increase (%)
#   FREERKNPU_PERF_REPEATS=3         repetitions; use minimum latency per shape
#   FREERKNPU_PERF_BASELINE=<path>   baseline file
#
# Exit codes: 0 passed, 1 failed, 77 hardware validation unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

driver=
save=0
bypass=0
build_dir=.ci/hardware

step_n=0
note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { step_n=$((step_n + 1)); printf '\n[hw %d/2] %s\n' "$step_n" "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        rknpu|rocket) driver=$1; shift ;;
        --save-baseline) save=1; shift ;;
        --bypass-clock-check) bypass=1; shift ;;
        *) die "expected driver, --save-baseline or --bypass-clock-check" ;;
    esac
done
[ -n "$driver" ] || driver=rknpu
if [ "$bypass" = 1 ]; then
    export FREERKNPU_SKIP_CLOCKS=1
fi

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
    local check=scripts/clock_check.sh
    local pin=scripts/clock_pin.sh
    local out
    step "clocks"
    [ -x "$check" ] || { note "  [!] $check is not executable"; return 1; }
    [ -x "$pin" ] || { note "  [!] $pin is not executable"; return 1; }
    if out=$("$check"); then
        note "  [ok] Clock configuration verified."
        return 0
    fi
    printf '%s\n' "$out"
    if [ "${FREERKNPU_SKIP_CLOCKS:-0}" = 1 ]; then
        note "  [!] Clock verification failed; continuing with the check bypassed."
        return 0
    fi
    note "  [!] Run sudo $pin before the hardware checks."
    return 1
}

# 77 means the driver is unavailable: not verified, never a pass.
driver_check() { # driver
    local drv=$1 log=$build_dir/test-$1.log rc
    step "driver check ($drv)"
    FREERKNPU_TRACE=1 "$build_dir/test-matmul" "$drv" > "$log" 2>&1
    rc=$?
    case $rc in
        0)  note "  [ok] $drv: passed" ;;
        77) note "  [?] $drv: unavailable (exit 77), not verified"
            if [ "$drv" = rocket ] && [ "${FREERKNPU_CI_REQUIRE_ROCKET:-0}" = 1 ]; then return 1; fi
            return 77 ;;
        *)  note "  [!] $drv: failed (exit $rc), see $log"
            return 1 ;;
    esac
}

require_rk3588 || exit 77
mkdir -p "$build_dir" || exit 1

clocks_ensure || exit 1
scripts/ci_build.sh --dir "$build_dir" --compiler g++ --shared ON --openmp ON \
    --tests '^api$' --jobs "${FREERKNPU_JOBS:-2}" || exit 1
driver_check "$driver"
rc=$?
case $rc in
    0) ;;
    77) exit 77 ;;
    *) exit 1 ;;
esac

perf_args=(--build-dir "$build_dir" --driver "$driver" --skip-clock-check)
[ "$save" = 1 ] && perf_args+=(--save-baseline)
scripts/ci_perf.sh "${perf_args[@]}" || exit $?
note "  [ok] Hardware validation complete: $driver"
