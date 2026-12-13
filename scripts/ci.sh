#!/usr/bin/env bash
# Run FreeRKNPU continuous integration checks.
#
# Supports local development, staged pre-commit checks,
# GitHub Actions build matrices, and RK3588 hardware validation.
#
# Usage:
#   scripts/ci.sh local
#       Check formatting, build, test, install and validate the consumer.
#
#   scripts/ci.sh pre-commit
#       Run local checks against the staged snapshot.
#
#   scripts/ci.sh matrix
#       Run one CI build configuration.
#
#   scripts/ci.sh hardware [rknpu|rocket] [--save-baseline] [--bypass-clock-check]
#       Verify clock configuration, build, test, check driver
#       functionality, and benchmark matmul performance.
#
# Environment:
#   FREERKNPU_JOBS=2                 parallel build jobs
#   CI_COMPILER=g++                  matrix compiler: g++ or clang++
#   CI_SHARED=ON                     matrix BUILD_SHARED_LIBS: ON or OFF
#   CI_OPENMP=ON                     matrix FREERKNPU_OPENMP (aarch64)
#   FREERKNPU_SKIP_CLOCKS=1          hardware: bypass clock verification failures
#   FREERKNPU_CI_REQUIRE_ROCKET=1    hardware: fail if Rocket is unavailable
#   FREERKNPU_PERF_TOLERANCE=10      hardware: allowed latency increase (%)
#   FREERKNPU_PERF_REPEATS=3         hardware: repetitions; use minimum latency per shape
#   FREERKNPU_PERF_BASELINE=<path>   hardware: baseline file
#                                    default: .ci/perf-baseline-<driver>.tsv
#
# Exit codes:
#   0   Passed.
#   1   Failed.
#   77  Hardware validation unavailable: unsupported SoC or unavailable driver.
#
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
jobs=${FREERKNPU_JOBS:-2}
mode=${1:-local}
[ $# -gt 0 ] && shift

step_n=0
note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { step_n=$((step_n + 1)); printf '\n[%d] %s\n' "$step_n" "$*"; }

format_gate() {
    local formatter
    step "format"
    git grep -nI -e '[[:blank:]]$' -e '^\(<<<<<<<\|=======\|>>>>>>>\)' -e $'\r'
    [ $? = 1 ] || return 1
    git ls-files -z -- '*.sh' '.githooks/*' | xargs -0 -r -n1 bash -n -- || return 1
    formatter=$(command -v clang-format-18 || command -v clang-format)
    if [ -n "$formatter" ]; then
        git ls-files -z -- '*.cpp' '*.h' | xargs -0 -r "$formatter" --dry-run --Werror -- || return 1
    else
        note "  [?] clang-format not installed, skipped"
    fi
    note "  [ok] format"
}

pre_commit() (
    git diff --cached --check || exit 1
    mkdir -p .ci || exit 1
    snapshot=$(mktemp -d "$PWD/.ci/staged.XXXXXXXX") || exit 1
    trap 'rm -rf -- "$snapshot"' EXIT
    git checkout-index --all --prefix="$snapshot/" || exit 1
    GIT_DIR=$(git rev-parse --absolute-git-dir) || exit 1
    GIT_INDEX_FILE=$(realpath "$(git rev-parse --git-path index)") || exit 1
    export GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE="$snapshot"
    bash "$snapshot/scripts/ci.sh" local
)

build_test() { # dir compiler shared openmp
    local dir=$1 compiler=$2 shared=$3 omp=$4
    local prefix="$PWD/$dir/install" consumer="$dir/consumer"
    mkdir -p "$dir" || return 1
    # Switching compilers in an existing CMake cache can discard the requested build options.
    rm -f "$dir/CMakeCache.txt" "$consumer/CMakeCache.txt" || return 1

    step "configure ($compiler, shared=$shared, openmp=$omp)"
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="$compiler" \
        -DBUILD_TESTING=ON \
        -DBUILD_SHARED_LIBS="$shared" \
        -DFREERKNPU_OPENMP="$omp" \
        -DFREERKNPU_BUILD_EXAMPLES=ON \
        -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror" \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_INSTALL_PREFIX="$prefix" \
        > "$dir/configure.log" 2>&1 || { tail -20 "$dir/configure.log"; return 1; }

    step "build"
    cmake --build "$dir" -j"$jobs" > "$dir/build.log" 2>&1 \
        || { tail -20 "$dir/build.log"; return 1; }

    step "test"
    local tests='.'
    if [ "$mode" = hardware ]; then tests='^api$'; fi
    (cd "$dir" && FREERKNPU_TRACE=1 ctest -R "$tests" --no-tests=error --output-on-failure --timeout 300) || return 1

    step "install and consumer"
    cmake --install "$dir" --prefix "$prefix" > "$dir/install.log" 2>&1 || { tail -20 "$dir/install.log"; return 1; }
    if [ -f "$dir/install_manifest.txt" ]; then
        grep -E '\.(so|a)$' "$dir/install_manifest.txt" | sed 's/^/  library: /'
    fi
    cmake -S tests/consumer -B "$consumer" -DCMAKE_CXX_COMPILER="$compiler" \
        -Dfreerknpu_DIR="$prefix/lib/cmake/freerknpu" \
        > "$dir/consumer.log" 2>&1 || { tail -20 "$dir/consumer.log"; return 1; }
    cmake --build "$consumer" -j"$jobs" >> "$dir/consumer.log" 2>&1 \
        || { tail -20 "$dir/consumer.log"; return 1; }
    LD_LIBRARY_PATH="$prefix/lib" "$consumer/consumer" || return 1
    note "  [ok] consumer"
}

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

clocks_status() { printf '  %-8s cur=%s max=%s\n' "$1" "$(cat "$2/cur_freq" 2>/dev/null)" "$(cat "$2/max_freq" 2>/dev/null)"; }

bench_run() { # binary driver logfile
    local bin=$1 driver=$2 log=$3
    {
        printf '=== %s %s %s\n' "$(date -Is)" "$(basename "$bin")" "$driver"
        clocks_status NPU /sys/class/devfreq/fdab0000.npu
    } >> "$log"
    if command -v taskset > /dev/null; then
        taskset -c 4-7 "$bin" "$driver" >> "$log" 2>&1
    else
        "$bin" "$driver" >> "$log" 2>&1
    fi
    local rc=$?
    clocks_status NPU /sys/class/devfreq/fdab0000.npu >> "$log"
    return $rc
}

# Rows are "<binary> M N K us", so the prepared and unprepared binaries never
# share a key. The prepared table carries prepare_ms before us/call.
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

perf_gate() { # rows baseline
    local rows=$1 baseline=$2 driver=$3 tolerance=${FREERKNPU_PERF_TOLERANCE:-10}
    [[ $tolerance =~ ^[0-9]+([.][0-9]+)?$ ]] || die "invalid tolerance: $tolerance"
    [ -f "$baseline" ] || { note "  [!] no baseline: $baseline (run with --save-baseline to create one)"; return 1; }
    head -1 "$baseline" | grep -q "^# freerknpu-perf 2 $driver " \
        || { note "  [!] baseline format changed: rerun with --save-baseline"; return 1; }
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
    ' "$baseline" "$rows" || return 1
    note "  [ok] Matmul latency within allowed regression tolerance (${tolerance}%)."
}

# 77 means the driver is unavailable: not verified, never a pass.
driver_check() { # driver
    local driver=$1 log=.ci/hardware/test-$1.log rc
    step "driver check ($driver)"
    FREERKNPU_TRACE=1 .ci/hardware/test-matmul "$driver" > "$log" 2>&1
    rc=$?
    case $rc in
        0)  note "  [ok] $driver: passed" ;;
        77) note "  [?] $driver: unavailable (exit 77), not verified"
            if [ "$driver" = rocket ] && [ "${FREERKNPU_CI_REQUIRE_ROCKET:-0}" = 1 ]; then return 1; fi
            return 77 ;;
        *)  note "  [!] $driver: failed (exit $rc), see $log"
            return 1 ;;
    esac
}

hardware() {
    local driver= save=0 bypass=0 arg
    for arg in "$@"; do
        case $arg in
            rknpu|rocket) driver=$arg ;;
            --save-baseline) save=1 ;;
            --bypass-clock-check) bypass=1 ;;
            *) die "expected driver, --save-baseline or --bypass-clock-check" ;;
        esac
    done
    [ -n "$driver" ] || driver=rknpu
    if [ "$bypass" = 1 ]; then
        export FREERKNPU_SKIP_CLOCKS=1
    fi
    local repeats=${FREERKNPU_PERF_REPEATS:-3} i
    [[ $repeats =~ ^[1-9][0-9]*$ ]] || die "invalid repeat count: $repeats"
    require_rk3588 || return 77
    mkdir -p .ci/hardware || return 1

    clocks_ensure || return 1
    build_test .ci/hardware g++ ON ON || return 1
    driver_check "$driver" || return $?

    step "benchmarks ($driver)"
    local log=.ci/hardware/bench-$driver.log rows=.ci/hardware/perf-$driver.tsv
    local baseline=${FREERKNPU_PERF_BASELINE:-$PWD/.ci/perf-baseline-$driver.tsv}
    : > "$log" || return 1
    for ((i = 0; i < repeats; i++)); do
        bench_run "$PWD/.ci/hardware/freerknpu-bench" "$driver" "$log" || return 1
        bench_run "$PWD/.ci/hardware/freerknpu-bench-prepared" "$driver" "$log" || return 1
    done
    # Use the minimum latency per shape to reduce the impact of
    # transient stalls on the performance regression gate.
    perf_rows "$log" | sort -k1,1 -k2,2n -k3,3n -k4,4n -k5,5n \
        | awk '!seen[$1" "$2" "$3" "$4]++' > "$rows" || return 1
    [ -s "$rows" ] || die "no benchmark rows"
    note "  repeats: $repeats, log: $log"
    note "  rows:    $rows"
    note ""
    note "  Minimum latency per shape:"
    printf '  %-24s %4s %5s %5s %9s %8s\n' "binary" "M" "N" "K" "us" "GFLOPS"
    awk '$1 !~ /^#/ && NF >= 5 { printf "  %-24s %4s %5s %5s %9s %8.1f\n", $1, $2, $3, $4, $5, 2 * $2 * $3 * $4 / $5 / 1e3 }' "$rows"
    note ""

    if [ $save = 1 ]; then
        mkdir -p "$(dirname "$baseline")" || return 1
        { printf '# freerknpu-perf 2 %s %s\n' "$driver" "$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)"
          cat "$rows"; } > "$baseline.new" || return 1
        mv "$baseline.new" "$baseline" || return 1
        note "  [ok] baseline written: $baseline"
    else
        perf_gate "$rows" "$baseline" "$driver" || return 1
    fi
    note "  [ok] Hardware validation complete: $driver"
}

# Modes

case $mode in
    local)      format_gate && build_test .ci/local "${CXX:-g++}" ON ON ;;
    pre-commit) pre_commit ;;
    matrix)
        format_gate || exit 1
        compiler=${CI_COMPILER:-g++}
        shared=${CI_SHARED:-ON}
        omp=${CI_OPENMP:-ON}
        [[ $shared =~ ^(ON|OFF)$ && $omp =~ ^(ON|OFF)$ ]] || die "CI_SHARED and CI_OPENMP must be ON or OFF"
        build_test ".ci/matrix-${compiler##*/}-$shared-$omp" "$compiler" "$shared" "$omp" ;;
    hardware)   hardware "$@" ;;
    *)          die "unknown mode '$mode' (local, pre-commit, matrix, hardware)" ;;
esac
