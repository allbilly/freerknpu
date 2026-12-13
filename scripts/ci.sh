#!/usr/bin/env bash
# The single entry point for every check: local, pre-commit, matrix, hardware.
#
# Usage:
#   scripts/ci.sh local                    format, build and unit-test the working tree
#   scripts/ci.sh pre-commit               the same, on the staged snapshot (used by .githooks/pre-commit)
#   scripts/ci.sh matrix                   one GitHub Actions cell; reads CI_COMPILER, CI_SHARED, CI_OPENMP
#   scripts/ci.sh hardware [rknpu|rocket]  RK3588: clocks, driver check, benchmarks; [--save-baseline]
#
# Environment:
#   FREERKNPU_JOBS=2                 parallel build jobs
#   CI_COMPILER=g++                  matrix compiler: g++ or clang++
#   CI_SHARED=ON                     matrix BUILD_SHARED_LIBS: ON or OFF
#   CI_OPENMP=ON                     matrix FREERKNPU_OPENMP (only meaningful on aarch64)
#   FREERKNPU_SKIP_CLOCKS=1          hardware: continue even though the clocks are not pinned
#   FREERKNPU_CI_REQUIRE_ROCKET=1    hardware: an unavailable Rocket driver fails the run
#   FREERKNPU_PERF_TOLERANCE=10      hardware: allowed regression against the baseline, percent
#   FREERKNPU_PERF_REPEATS=3         hardware: benchmark repetitions; the fastest time per shape counts
#   FREERKNPU_PERF_BASELINE=<path>   hardware: baseline file, default .ci/perf-baseline-<driver>.tsv
#
# Exit codes: 0 pass, 1 fail, 77 not verified: not an RK3588, or the requested driver did not run.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
jobs=${FREERKNPU_JOBS:-2}
mode=${1:-local}
[ $# -gt 0 ] && shift

note() { printf '%s\n' "$*"; }
die() { printf 'ci: %s\n' "$*" >&2; exit 1; }
step() { printf '\n== %s ==\n' "$*"; }

# Formatting

# A formatter is enforced only when the repository carries a config for it.
hygiene() {
    if [ "${1:-tree}" = staged ]; then
        git diff --cached --check || return 1
    elif git grep -nI -e '[[:blank:]]$' -e '^\(<<<<<<<\|=======\|>>>>>>>\)' -e $'\r'; then
        return 1
    fi
}

shell_syntax() {
    local target=${1:-tree} f
    if [ "$target" = staged ]; then
        while IFS= read -r f; do
            bash -n <(git show ":$f") || { printf '  FAIL %s: shell syntax\n' "$f"; return 1; }
        done < <(git diff --cached --name-only --diff-filter=ACMR -- '*.sh' '.githooks/*')
    else
        while IFS= read -r f; do
            bash -n "$f" || { printf '  FAIL %s: shell syntax\n' "$f"; return 1; }
        done < <(git ls-files -- '*.sh' '.githooks/*')
    fi
}

clang_format_check() {
    [ -f .clang-format ] || return 0
    command -v clang-format > /dev/null || { note "  clang-format not installed, skipped"; return 0; }
    while IFS= read -r f; do
        clang-format --dry-run --Werror "$f" || { printf '  FAIL %s: clang-format\n' "$f"; return 1; }
    done < <(git ls-files -- '*.cpp' '*.h')
}

# Unstaged edits to a staged file would hide the commit behind the working tree.
staged_snapshot() {
    local overlap f
    overlap=$(comm -12 <(git diff --cached --name-only --diff-filter=ACMR | sort) \
                       <(git diff --name-only | sort))
    [ -z "$overlap" ] && return 0
    while IFS= read -r f; do printf '  FAIL %s: staged and unstaged changes\n' "$f"; done <<< "$overlap"
    note "  commit or stash the remaining edits before committing"
    return 1
}

format_gate() {
    local target=${1:-tree}
    step "format ($target)"
    hygiene "$target" || return 1
    shell_syntax "$target" || return 1
    clang_format_check || return 1
    if [ "$target" = staged ]; then staged_snapshot || return 1; fi
    note "  format OK"
}

# Build and test

build_test() { # dir compiler shared openmp
    local dir=$1 compiler=$2 shared=$3 omp=$4 tag
    tag=$(printf '%s' "$compiler-$shared-$omp" | tr '+' 'p')
    local prefix="$PWD/.ci/prefix-$tag"
    mkdir -p .ci "$dir"

    step "configure ($compiler, shared=$shared, openmp=$omp)"
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="$compiler" \
        -DBUILD_SHARED_LIBS="$shared" \
        -DFREERKNPU_OPENMP="$omp" \
        -DFREERKNPU_BUILD_EXAMPLES=ON \
        -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror" \
        -DCMAKE_INSTALL_PREFIX="$prefix" \
        > "$dir/configure.log" 2>&1 || { tail -20 "$dir/configure.log"; return 1; }

    step "build"
    cmake --build "$dir" -j"$jobs" || return 1

    step "test"
    FREERKNPU_TRACE=1 ctest --test-dir "$dir" --output-on-failure --timeout 300 || return 1

    step "install and consumer"
    cmake --install "$dir" > "$dir/install.log" 2>&1 || { tail -20 "$dir/install.log"; return 1; }
    cmake -S tests/consumer -B "$dir/consumer" -DCMAKE_PREFIX_PATH="$prefix" \
        > "$dir/consumer.log" 2>&1 || { tail -20 "$dir/consumer.log"; return 1; }
    cmake --build "$dir/consumer" -j"$jobs" >> "$dir/consumer.log" 2>&1 \
        || { tail -20 "$dir/consumer.log"; return 1; }
    LD_LIBRARY_PATH="$prefix/lib" "$dir/consumer/consumer" || return 1
    note "  consumer OK"
}

# Hardware

require_rk3588() {
    local compatible
    compatible=$(tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null) || compatible=
    case $compatible in
        *rockchip,rk3588*) return 0 ;;
    esac
    note "ci: not an RK3588, hardware mode unavailable"
    return 77
}

clocks_ensure() {
    local script=$PWD/scripts/prepare_clocks_rk3588.sh
    step "clocks"
    [ -x "$script" ] || { note "  FAIL $script is not executable"; return 1; }
    "$script" --verify && return 0
    if [ "${FREERKNPU_SKIP_CLOCKS:-0}" = 1 ]; then
        note "  WARNING: clocks are not pinned and FREERKNPU_SKIP_CLOCKS=1"
        return 0
    fi
    if [ "$(id -u)" -eq 0 ]; then
        "$script" || return 1
    else
        sudo -n "$script" || { note "  pinning needs root: run sudo $script, or set FREERKNPU_SKIP_CLOCKS=1"; return 1; }
    fi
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
            if (prep) print kind, $(NF-5), $(NF-4), $(NF-3), $(NF-1)
            else      print kind, $(NF-4), $(NF-3), $(NF-2), $(NF-1)
        }
    ' "$@"
}

perf_gate() { # rows baseline
    local rows=$1 baseline=$2 tolerance=${FREERKNPU_PERF_TOLERANCE:-10}
    [ -s "$rows" ] || { note "  FAIL no benchmark rows"; return 1; }
    [ -f "$baseline" ] || { note "  no baseline yet: $baseline (run with --save-baseline to create one)"; return 0; }
    head -1 "$baseline" | grep -q '^# freerknpu-perf 2 ' \
        || { note "  FAIL baseline format changed: rerun with --save-baseline"; return 1; }
    awk -v tol="$tolerance" '
        NR == FNR { if ($1 !~ /^#/) base[$1" "$2" "$3" "$4] = $5; next }
        { key = $1" "$2" "$3" "$4
          if (key in base) {
              limit = base[key] * (1 + tol / 100)
              if ($5 + 0 > limit) {
                  printf "  FAIL %s M=%s N=%s K=%s: %.1f us exceeds %.1f us (baseline %.1f, +%s%%)\n", $1, $2, $3, $4, $5, limit, base[key], tol
                  bad = 1
              }
          } }
        END { exit bad }
    ' "$baseline" "$rows" || return 1
    note "  perf within ${tolerance}% of baseline"
}

# 77 means the driver is unavailable: not verified, never a pass.
driver_check() { # driver
    local driver=$1 log=.ci/hardware/test-$1.log rc
    step "driver check ($driver)"
    FREERKNPU_TRACE=1 .ci/hardware/test-matmul "$driver" > "$log" 2>&1
    rc=$?
    case $rc in
        0)  note "  $driver: passed" ;;
        77) note "  $driver: unavailable (exit 77), not verified"
            if [ "$driver" = rocket ] && [ "${FREERKNPU_CI_REQUIRE_ROCKET:-0}" = 1 ]; then return 1; fi
            return 77 ;;
        *)  note "  $driver: failed (exit $rc), see $log"
            return 1 ;;
    esac
}

hardware() {
    local driver=${1:-rknpu} save=0
    case $driver in rknpu|rocket) ;; *) die "driver must be rknpu or rocket" ;; esac
    [ "${2:-}" = --save-baseline ] && save=1
    require_rk3588 || return 77
    mkdir -p .ci/hardware

    clocks_ensure || return 1
    build_test .ci/hardware g++ ON ON || return 1
    driver_check "$driver" || return $?

    step "benchmarks ($driver)"
    local log=.ci/hardware/bench-$driver.log rows=.ci/hardware/perf-$driver.tsv
    local baseline=${FREERKNPU_PERF_BASELINE:-$PWD/.ci/perf-baseline-$driver.tsv}
    local repeats=${FREERKNPU_PERF_REPEATS:-3} i
    : > "$log"
    for ((i = 0; i < repeats; i++)); do
        bench_run "$PWD/.ci/hardware/freerknpu-bench" "$driver" "$log" || return 1
        bench_run "$PWD/.ci/hardware/freerknpu-bench-prepared" "$driver" "$log" || return 1
    done
    # The fastest time per shape: small shapes are otherwise dominated by
    # transient stalls, which would flake the gate.
    perf_rows "$log" | sort -k1,1 -k2,2n -k3,3n -k4,4n -k5,5n \
        | awk '!seen[$1" "$2" "$3" "$4]++' > "$rows"
    note "  repeats: $repeats, log: $log"
    note "  rows:    $rows"

    mkdir -p "$(dirname "$baseline")"
    if [ $save = 1 ]; then
        { printf '# freerknpu-perf 2 %s %s\n' "$driver" "$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)"
          cat "$rows"; } > "$baseline"
        note "  baseline written: $baseline"
    else
        perf_gate "$rows" "$baseline" || return 1
    fi
    note "  hardware run complete: $driver"
}

# Modes

case $mode in
    local)      format_gate tree && build_test .ci/local "${CXX:-g++}" ON ON ;;
    pre-commit) format_gate staged && build_test .ci/local "${CXX:-g++}" ON ON ;;
    matrix)
        format_gate tree || exit 1
        build_test ".ci/matrix-${CI_COMPILER:-g++}-${CI_SHARED:-ON}-${CI_OPENMP:-ON}" \
            "${CI_COMPILER:-g++}" "${CI_SHARED:-ON}" "${CI_OPENMP:-ON}" ;;
    hardware)   hardware "$@" ;;
    *)          die "unknown mode '$mode' (local, pre-commit, matrix, hardware)" ;;
esac
