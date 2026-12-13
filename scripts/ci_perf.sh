#!/usr/bin/env bash
# Validate FreeRKNPU matmul latency on RK3588.
#
# Usage: scripts/ci_perf.sh [options]
#   --build-dir DIR    directory with built benchmarks (default .ci/hardware)
#   --driver NAME      rknpu or rocket (default rknpu)
#   --save-baseline    record the measured latency instead of comparing it
#   --skip-clock-check caller already verified the clock configuration
#   --bypass-clock-check run without verifying the clock configuration
#
# Environment:
#   FREERKNPU_SKIP_CLOCKS=1          same as --bypass-clock-check
#   FREERKNPU_PERF_TOLERANCE=10      allowed latency increase (%)
#   FREERKNPU_PERF_REPEATS=3         repetitions; use minimum latency per shape
#   FREERKNPU_PERF_BASELINE=<path>   baseline file
#                                    default: .ci/perf-baseline-<driver>.tsv
#
# Exit codes: 0 passed, 1 failed, 77 driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

build_dir=.ci/hardware
driver=rknpu
save=0
skip_clock=0
bypass=0

step_n=0
step_total=1
note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { step_n=$((step_n + 1)); printf '\n[perf %d/%d] %s\n' "$step_n" "$step_total" "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        --build-dir) build_dir=${2:?}; shift 2 ;;
        --driver) driver=${2:?}; shift 2 ;;
        --save-baseline) save=1; shift ;;
        --skip-clock-check) skip_clock=1; shift ;;
        --bypass-clock-check) bypass=1; shift ;;
        *) die "unknown argument: $1" ;;
    esac
done

case $driver in
    rknpu|rocket) ;;
    *) die "driver must be rknpu or rocket" ;;
esac

repeats=${FREERKNPU_PERF_REPEATS:-3}
[[ $repeats =~ ^[1-9][0-9]*$ ]] || die "invalid repeat count: $repeats"

build_dir=$(realpath -m "$build_dir") || exit 1
bench=$build_dir/freerknpu-bench
[ -d "$build_dir" ] || die "missing build directory: $build_dir"
[ -x "$bench" ] || die "missing $bench; run scripts/ci_build.sh first"

build_info=$build_dir/build-info
compiler=unknown
shared=unknown
openmp=unknown
if [ -f "$build_info" ]; then
    compiler=$(sed -n 's/^compiler=//p' "$build_info")
    shared=$(sed -n 's/^shared=//p' "$build_info")
    openmp=$(sed -n 's/^openmp=//p' "$build_info")
fi

log=$build_dir/bench-$driver.log
rows=$build_dir/perf-$driver.tsv
baseline=${FREERKNPU_PERF_BASELINE:-$PWD/.ci/perf-baseline-$driver.tsv}

clock_state=checked
if [ "$skip_clock" = 0 ] && [ "$bypass" = 0 ] && [ "${FREERKNPU_SKIP_CLOCKS:-0}" != 1 ]; then
    step_total=2
    step "clocks"
    scripts/clock_check.sh || exit 1
elif [ "$skip_clock" = 0 ]; then
    clock_state=bypassed
    note "[!] Clock verification bypassed."
fi
if [ "$skip_clock" = 1 ] && [ "$bypass" = 0 ] && [ "${FREERKNPU_SKIP_CLOCKS:-0}" != 1 ]; then
    clock_state=verified-by-caller
fi
if [ "$bypass" = 1 ] || [ "${FREERKNPU_SKIP_CLOCKS:-0}" = 1 ]; then
    clock_state=bypassed
fi
if [ "$save" = 1 ] && [ "$clock_state" = bypassed ]; then
    die "refusing to save a baseline with clock verification bypassed"
fi

clocks_status() { printf '  %-8s cur=%s max=%s\n' "$1" "$(cat "$2/cur_freq" 2>/dev/null)" "$(cat "$2/max_freq" 2>/dev/null)"; }

bench_run() { # binary label driver mode logfile
    local bin=$1 label=$2 drv=$3 mode=$4 out=$5
    {
        printf '=== %s %s %s\n' "$(date -Is)" "$label" "$drv"
        clocks_status NPU /sys/class/devfreq/fdab0000.npu
    } >> "$out"
    if command -v taskset > /dev/null; then
        taskset -c 4-7 "$bin" "$drv" "$mode" >> "$out" 2>&1
    else
        "$bin" "$drv" "$mode" >> "$out" 2>&1
    fi
    local rc=$?
    clocks_status NPU /sys/class/devfreq/fdab0000.npu >> "$out"
    return $rc
}

# Rows are "<label> M N K us"; the labels differ by mode, so prepared and
# unprepared rows never share a key. The prepared table carries prepare_ms
# before us/call.
perf_rows() {
    awk '
        /^=== / { kind = $3; next }
        /^op / { prep = ($0 ~ /prepare_ms/); next }
        kind != "" && NF >= 7 && $NF ~ /^[0-9.]+$/ {
            m = prep ? $(NF-5) : $(NF-4)
            n = prep ? $(NF-4) : $(NF-3)
            k = prep ? $(NF-3) : $(NF-2)
            us = $(NF-1)
            if (m ~ /^[0-9]+$/ && n ~ /^[0-9]+$/ && k ~ /^[0-9]+$/ && us ~ /^[0-9.]+$/ && m > 0 && n > 0 && k > 0 && us > 0)
                print kind, m, n, k, us
        }
    ' "$@"
}

perf_gate() { # rows baseline driver
    local rows_file=$1 baseline_file=$2 drv=$3 tolerance=${FREERKNPU_PERF_TOLERANCE:-10}
    [[ $tolerance =~ ^[0-9]+([.][0-9]+)?$ ]] || die "invalid tolerance: $tolerance"
    [ -f "$baseline_file" ] || { note "  [!] no baseline: $baseline_file (run with --save-baseline to create one)"; return 1; }
    head -1 "$baseline_file" | grep -q "^# freerknpu-perf 2 $drv " \
        || { note "  [!] baseline format changed: rerun with --save-baseline"; return 1; }
    head -1 "$baseline_file" | grep -q 'clocks=bypassed' \
        && { note "  [!] baseline was recorded with clock verification bypassed"; return 1; }
    awk -v tol="$tolerance" '
        NR == FNR { if ($1 !~ /^#/) base[$1" "$2" "$3" "$4] = $5; next }
        { key = $1" "$2" "$3" "$4
          if (key in base) {
              limit = base[key] * (1 + tol / 100)
              if ($5 + 0 > limit) {
                  printf "  [!] %s M=%s N=%s K=%s: %.1f us exceeds %.1f us (baseline %.1f, +%s%%)\n", $1, $2, $3, $4, $5, limit, base[key], tol
                  bad = 1
              }
              delete base[key]
          } else { print "  [!] missing baseline for", key; bad = 1 } }
        END {
            for (key in base) { print "  [!] missing result for", key; bad = 1 }
            exit bad
        }
    ' "$baseline_file" "$rows_file" || return 1
    note "  [ok] Matmul latency within allowed regression tolerance (${tolerance}%)."
}

step "benchmarks ($driver)"
: > "$log" || exit 1
for ((i = 0; i < repeats; i++)); do
    bench_run "$bench" freerknpu-bench "$driver" --unprepared "$log" || {
        rc=$?
        [ "$rc" = 77 ] && note "[?] driver unavailable (exit 77), not verified"
        exit "$rc"
    }
    bench_run "$bench" freerknpu-bench-prepared "$driver" --prepared "$log" || {
        rc=$?
        [ "$rc" = 77 ] && note "[?] driver unavailable (exit 77), not verified"
        exit "$rc"
    }
done
# Use the minimum latency per shape to reduce the impact of
# transient stalls on the performance regression gate.
perf_rows "$log" | sort -k1,1 -k2,2n -k3,3n -k4,4n -k5,5n \
    | awk '!seen[$1" "$2" "$3" "$4]++' > "$rows" || exit 1
[ -s "$rows" ] || die "no benchmark rows"
note "  repeats: $repeats, log: $log"
note "  rows:    $rows"
note ""
note "  Minimum latency per shape:"
printf '  %-24s %4s %5s %5s %9s %8s\n' "mode" "M" "N" "K" "us" "GFLOPS"
awk '$1 !~ /^#/ && NF >= 5 { printf "  %-24s %4s %5s %5s %9s %8.1f\n", $1, $2, $3, $4, $5, 2 * $2 * $3 * $4 / $5 / 1e3 }' "$rows"
note ""

if [ "$save" = 1 ]; then
    mkdir -p "$(dirname "$baseline")" || exit 1
    npu_hz=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null || true)
    cpu_khz=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null || true)
    if command -v taskset > /dev/null; then affinity=4-7; else affinity=none; fi
    { printf '# freerknpu-perf 2 %s %s kernel=%s compiler=%s shared=%s openmp=%s clocks=%s npu_hz=%s cpu_khz=%s affinity=%s\n' \
        "$driver" "$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)" \
        "$(uname -r)" "$compiler" "$shared" "$openmp" "$clock_state" "${npu_hz:-unknown}" "${cpu_khz:-unknown}" "$affinity"
      cat "$rows"; } > "$baseline.new" || exit 1
    mv "$baseline.new" "$baseline" || exit 1
    note "  [ok] baseline written: $baseline"
else
    perf_gate "$rows" "$baseline" "$driver" || exit 1
fi
