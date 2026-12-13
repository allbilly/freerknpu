#!/usr/bin/env bash
# scripts/ci.sh — the single entry point for every check.
#
# Usage:
#   scripts/ci.sh local                    format, build and unit-test the working tree
#   scripts/ci.sh pre-commit               same, but format-check the staged blobs (used by .githooks/pre-commit)
#   scripts/ci.sh matrix                   one GitHub Actions cell; reads CI_COMPILER, CI_SHARED, CI_OPENMP
#   scripts/ci.sh hardware [rknpu|rocket]  RK3588: clocks, full ctest, benchmarks; [--save-baseline]
#
# Environment:
#   FREERKNPU_JOBS=2                 parallel build jobs
#   CI_COMPILER=g++                  matrix compiler: g++ or clang++
#   CI_SHARED=ON                     matrix BUILD_SHARED_LIBS: ON or OFF
#   CI_OPENMP=ON                     matrix FREERKNPU_OPENMP (only meaningful on aarch64)
#   FREERKNPU_SKIP_CLOCKS=1          hardware: do not pin clocks; they must already be pinned
#   FREERKNPU_CI_REQUIRE_ROCKET=1    hardware: a skipped Rocket test fails the run
#   FREERKNPU_PERF_TOLERANCE=10      hardware: allowed regression against the baseline, percent
#
# Exit codes: 0 pass, 1 fail, 77 hardware unavailable (not an RK3588 or no usable NPU node).
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
root=$PWD
jobs=${FREERKNPU_JOBS:-2}
mode=${1:-local}
[ $# -gt 0 ] && shift

note() { printf '%s\n' "$*"; }
die() { printf 'ci: %s\n' "$*" >&2; exit 1; }
step() { printf '\n== %s ==\n' "$*"; }

# ---------------------------------------------------------------- formatting
# Hygiene every commit must satisfy. A formatter is enforced only when the
# repository carries a config for it, so adding .clang-format turns it on.
hygiene() {
    local target=${1:-tree}
    python3 - "$target" <<'PY'
import subprocess, sys

target = sys.argv[1]
if target == "staged":
    files = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                           capture_output=True, text=True, check=True).stdout.split()
    read = lambda path: subprocess.run(["git", "show", ":" + path], capture_output=True).stdout
else:
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    read = lambda path: open(path, "rb").read()

bad = 0
for path in files:
    try:
        data = read(path)
    except OSError:
        continue
    if b"\0" in data[:8000]:
        continue
    name = path if target == "tree" else path + " (staged)"
    if b"\r\n" in data:
        print(f"  FAIL {name}: CRLF line ending")
        bad = 1
    lines = data.split(b"\n")
    for number, line in enumerate(lines, 1):
        if line != line.rstrip():
            print(f"  FAIL {name}:{number}: trailing whitespace")
            bad = 1
        if line.startswith((b"<<<<<<<", b">>>>>>>")) or line.rstrip() == b"=======":
            print(f"  FAIL {name}:{number}: merge conflict marker")
            bad = 1
    if data and not data.endswith(b"\n"):
        print(f"  FAIL {name}: missing final newline")
        bad = 1
sys.exit(1 if bad else 0)
PY
}

shell_syntax() {
    local target=${1:-tree} files
    if [ "$target" = staged ]; then
        files=$(git diff --cached --name-only --diff-filter=ACMR -- '*.sh' '.githooks/*')
        for f in $files; do
            git show ":$f" > "$root/.ci/hook-check.sh" || return 1
            bash -n "$root/.ci/hook-check.sh" || { printf '  FAIL %s: shell syntax\n' "$f"; return 1; }
        done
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

format_gate() {
    local target=${1:-tree}
    step "format ($target)"
    mkdir -p .ci
    hygiene "$target" || return 1
    shell_syntax "$target" || return 1
    clang_format_check || return 1
    note "  format OK"
}

# ------------------------------------------------------------ build and test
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

# ---------------------------------------------------------------- hardware
require_rk3588() {
    local compatible
    compatible=$(tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null) || compatible=
    case $compatible in
        *rockchip,rk3588*) return 0 ;;
    esac
    note "ci: not an RK3588, hardware mode unavailable"
    return 77
}

clocks_status() { printf '  %-8s cur=%s max=%s\n' "$1" "$(cat "$2/cur_freq" 2>/dev/null)" "$(cat "$2/max_freq" 2>/dev/null)"; }

clocks_ensure() {
    local script=$PWD/scripts/prepare_clocks_rk3588.sh
    step "clocks"
    local npu=/sys/class/devfreq/fdab0000.npu dmc=/sys/class/devfreq/dmc gpu=/sys/class/devfreq/fb000000.gpu
    clocks_status NPU "$npu"; clocks_status DDR "$dmc"; clocks_status GPU "$gpu"
    if [ "$(cat "$npu/min_freq" 2>/dev/null)" = 1000000000 ] &&
       [ "$(cat "$dmc/cur_freq" 2>/dev/null)" = 2112000000 ] &&
       [ "$(cat /sys/devices/system/cpu/cpufreq/policy6/scaling_governor 2>/dev/null)" = performance ]; then
        note "  already pinned"
        return 0
    fi
    [ "${FREERKNPU_SKIP_CLOCKS:-0}" = 1 ] && { note "  not pinned and FREERKNPU_SKIP_CLOCKS=1"; return 0; }
    [ -x "$script" ] || { note "  $script missing"; return 1; }
    if [ "$(id -u)" -eq 0 ]; then "$script" || return 1
    else sudo -n "$script" || { note "  pinning needs root: run sudo $script or set FREERKNPU_SKIP_CLOCKS=1"; return 1; }; fi
}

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

# Header-aware: bench-prepared adds a prepare_ms column before us/call.
perf_rows() {
    awk '
        /^op / { prep = ($0 ~ /prepare_ms/); next }
        NF >= 7 && $NF ~ /^[0-9.]+$/ {
            if (prep) print $(NF-5), $(NF-4), $(NF-3), $(NF-1)
            else      print $(NF-4), $(NF-3), $(NF-2), $(NF-1)
        }
    ' "$1" | sort -u
}

perf_gate() { # log baseline_file
    local log=$1 baseline=$2 tolerance=${FREERKNPU_PERF_TOLERANCE:-10}
    [ -f "$baseline" ] || { note "  no perf baseline yet: $baseline (run with --save-baseline to create one)"; return 0; }
    awk -v tol="$tolerance" '
        NR == FNR { base[$1" "$2" "$3] = $4; next }
        { key = $1" "$2" "$3"; if (key in base) {
              limit = base[key] * (1 + tol / 100)
              if ($4 + 0 > limit) { printf "  FAIL M=%s N=%s K=%s: %.1f us exceeds %.1f us (baseline %.1f, +%s%%)\n", $1, $2, $3, $4, limit, base[key], tol; bad = 1 }
          } }
        END { exit bad }
    ' "$baseline" <(perf_rows "$log") || return 1
    note "  perf within ${tolerance}% of baseline"
}

hardware() {
    local driver=${1:-rknpu} save=0
    case $driver in rknpu|rocket) ;; *) die "driver must be rknpu or rocket" ;; esac
    [ "${2:-}" = --save-baseline ] && save=1
    require_rk3588 || return 77
    mkdir -p .ci/hardware

    clocks_ensure || return 1
    build_test .ci/hardware g++ ON ON || return 1

    step "benchmarks ($driver)"
    local log=.ci/hardware/bench-$driver.log
    : > "$log"
    bench_run "$PWD/.ci/hardware/freerknpu-bench" "$driver" "$log" || return 1
    bench_run "$PWD/.ci/hardware/freerknpu-bench-prepared" "$driver" "$log" || return 1
    note "  log: $log"

    local baseline=.ci/perf-baseline-$driver.tsv
    if [ $save = 1 ]; then
        { printf '# %s %s\n' "$driver" "$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)"
          perf_rows "$log"; } > "$baseline"
        note "  baseline written: $baseline"
    else
        perf_gate "$log" "$baseline" || return 1
    fi

    # Exit 77 means the driver is unavailable, which is "not verified", never a pass.
    step "driver check ($driver)"
    local rc=0
    FREERKNPU_TRACE=1 .ci/hardware/test-matmul "$driver" > ".ci/hardware/test-$driver.log" 2>&1
    rc=$?
    case $rc in
        0) note "  $driver: passed" ;;
        77) note "  $driver: skipped (exit 77), not verified"
            if [ "$driver" = rocket ] && [ "${FREERKNPU_CI_REQUIRE_ROCKET:-0}" = 1 ]; then
                note "  FREERKNPU_CI_REQUIRE_ROCKET=1 and Rocket is unavailable"
                return 1
            fi ;;
        *) note "  $driver: failed (exit $rc), see .ci/hardware/test-$driver.log"
           return 1 ;;
    esac
    note "  hardware run complete: $driver"
}

# ------------------------------------------------------------------- modes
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
