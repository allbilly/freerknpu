#!/usr/bin/env bash
# Run the optional FreeRKNPU M/N/K sweep and record benchmark metadata.
#
# Usage: scripts/bench_sweep.sh [options]
#   --driver rknpu|rocket            driver (default rknpu)
#   --prepared|--unprepared|--all    modes (sweep default both)
#   --reps N                         timed runs per shape (default 3)
#   --m LIST --n LIST --k LIST       comma-separated dimensions
#   --csv PATH                       output (default freerknpu-sweep.csv)
#   --binary PATH                    benchmark binary (default build/freerknpu-bench)
#   --skip-clock-check               run without verifying clocks
#   --rknn                           also run the optional RKNN comparison
#
# The fixed benchmark modes used by scripts/ci_perf.sh remain the regression gate.
# Exit codes: 0 passed, 1 failed, 77 driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

driver=rknpu
mode=
reps=3
csv=freerknpu-sweep.csv
binary=build/freerknpu-bench
skip_clock=0
rknn=0
extra=()

while [ $# -gt 0 ]; do
    case $1 in
        --driver) driver=${2:?}; shift 2 ;;
        --prepared|--unprepared|--all) mode=$1; shift ;;
        --reps) reps=${2:?}; shift 2 ;;
        --m|--n|--k) extra+=("$1" "${2:?}"); shift 2 ;;
        --csv) csv=${2:?}; shift 2 ;;
        --binary) binary=${2:?}; shift 2 ;;
        --skip-clock-check) skip_clock=1; shift ;;
        --rknn) rknn=1; shift ;;
        *) printf '[!] unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

case $driver in
    rknpu|rocket) ;;
    *) printf '[!] driver must be rknpu or rocket\n' >&2; exit 2 ;;
esac
[ -x "$binary" ] || { printf '[!] missing %s; build with -DFREERKNPU_BUILD_EXAMPLES=ON\n' "$binary" >&2; exit 1; }

clocks=verified
if [ "$skip_clock" = 1 ]; then
    clocks=bypassed
    printf '[!] Clock verification bypassed.\n'
elif ! scripts/clock_check.sh; then
    printf '[!] Run sudo scripts/clock_pin.sh before the sweep.\n' >&2
    exit 1
fi

build_dir=$(dirname "$binary")
compiler=unknown
shared=unknown
openmp=unknown
if [ -f "$build_dir/build-info" ]; then
    compiler=$(sed -n 's/^compiler=//p' "$build_dir/build-info")
    shared=$(sed -n 's/^shared=//p' "$build_dir/build-info")
    openmp=$(sed -n 's/^openmp=//p' "$build_dir/build-info")
elif [ -f "$build_dir/CMakeCache.txt" ]; then
    compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$build_dir/CMakeCache.txt")
fi

kernel=$(uname -r)
commit=$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)
npu_hz=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null || true)
cpu_khz=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null || true)
if command -v taskset > /dev/null; then
    affinity=4-7
    run=(taskset -c 4-7)
else
    affinity=none
    run=()
fi

mkdir -p "$(dirname "$csv")" || exit 1
tmp=$csv.tmp
rknn_tmp=
trap 'rm -f -- "$tmp" "$rknn_tmp"' EXIT

args=("$driver" --sweep --csv "$tmp" --reps "$reps")
[ -n "$mode" ] && args+=("$mode")
args+=("${extra[@]}")
"${run[@]}" "$binary" "${args[@]}" || {
    rc=$?
    printf '[!] sweep failed (exit %s)\n' "$rc" >&2
    exit "$rc"
}

{
    printf '# freerknpu-sweep 1\n'
    printf '# commit=%s kernel=%s driver=%s compiler=%s shared=%s openmp=%s clocks=%s npu_hz=%s cpu_khz=%s affinity=%s reps=%s\n' \
        "$commit" "$kernel" "$driver" "$compiler" "$shared" "$openmp" "$clocks" \
        "${npu_hz:-unknown}" "${cpu_khz:-unknown}" "$affinity" "$reps"
    cat "$tmp"
} > "$csv" || exit 1
rm -f "$tmp"
printf '[ok] sweep CSV: %s\n' "$csv"

if [ "$rknn" = 1 ]; then
    if [ "$mode" = --unprepared ]; then
        printf '[?] RKNN comparison is prepared-only; skipped\n'
        exit 0
    fi
    rknn_bin=$build_dir/freerknpu-bench-rknn
    [ -x "$rknn_bin" ] || {
        printf '[!] missing %s; build with -DFREERKNPU_BUILD_RKNN=ON and the RKNN SDK\n' "$rknn_bin" >&2
        exit 1
    }
    rknn_csv=${csv%.csv}.rknn.csv
    rknn_tmp=$rknn_csv.tmp
    rknn_args=(--csv "$rknn_tmp" --reps "$reps")
    rknn_args+=("${extra[@]}")
    "${run[@]}" "$rknn_bin" "${rknn_args[@]}" || {
        rc=$?
        printf '[!] RKNN sweep failed (exit %s)\n' "$rc" >&2
        exit "$rc"
    }
    {
        printf '# freerknpu-sweep 1\n'
        printf '# commit=%s kernel=%s backend=rknn driver=rknnrt clocks=%s npu_hz=%s cpu_khz=%s affinity=%s reps=%s\n' \
            "$commit" "$kernel" "$clocks" "${npu_hz:-unknown}" "${cpu_khz:-unknown}" "$affinity" "$reps"
        cat "$rknn_tmp"
    } > "$rknn_csv" || exit 1
    printf '[ok] RKNN CSV: %s\n' "$rknn_csv"
fi
