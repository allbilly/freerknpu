#!/usr/bin/env bash
# Validate FreeRKNPU matmul latency on RK3588.
#
# Usage: scripts/ci_perf.sh --build-dir DIR --driver NAME [--save-baseline | --runner TARGET]
#
# These arguments are internal; ci_hardware.sh supplies them. The policy is
# fixed: 10% tolerance, 3 repetitions, clocks verified.
#
# Exit codes: 0 passed, 1 failed, 77 driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
source scripts/board_lock.sh

build_dir=.ci/build
driver=rknpu
save=0
runner=
tolerance=10
repeats=3

step_n=0
step_total=2
note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { step_n=$((step_n + 1)); printf '\n[perf %d/%d] %s\n' "$step_n" "$step_total" "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        --build-dir) build_dir=${2:?}; shift 2 ;;
        --driver) driver=${2:?}; shift 2 ;;
        --save-baseline) save=1; shift ;;
        --runner) runner=${2:?}; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

case $driver in
    rknpu|rocket) ;;
    *) die "driver must be rknpu or rocket" ;;
esac

build_dir=$(realpath -m "$build_dir") || exit 1
bench=$build_dir/freerknpu-bench
[ -d "$build_dir" ] || die "missing build directory: $build_dir"
[ -x "$bench" ] || die "missing $bench; run scripts/ci_build.sh first"

cache=$build_dir/CMakeCache.txt
compiler=unknown
shared=unknown
build_type=
cxx_flags=
if [ -f "$cache" ]; then
    compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$cache")
    shared=$(sed -n 's/^BUILD_SHARED_LIBS:[^=]*=//p' "$cache")
    build_type=$(sed -n 's/^CMAKE_BUILD_TYPE:[^=]*=//p' "$cache")
    cxx_flags=$(sed -n 's/^CMAKE_CXX_FLAGS:[^=]*=//p' "$cache")
fi
if [ -n "$build_type" ] && [ "$build_type" != Release ]; then
    die "refusing performance run from $build_type build; reconfigure a Release build"
fi
if printf '%s\n' "$cxx_flags" | grep -q -- '-fsanitize'; then
    die "refusing performance run from a sanitizer build; use a separate Release build"
fi
openmp=OFF
if ldd "$bench" 2>/dev/null | grep -qE 'libgomp|libomp' || nm "$bench" 2>/dev/null | grep -q 'GOMP_'; then
    openmp=ON
fi

log=$build_dir/bench-$driver.log
rows=$build_dir/perf-$driver.tsv
profile=$driver
if [[ $driver == rocket ]]; then
    profile=rocket-stock
    if [[ -e /sys/module/rocket/parameters/rocket_npu_clk_hz ]]; then
        profile=rocket-patched
    fi
fi
baseline="$PWD/.ci/perf-baseline-$profile.tsv"
note "  Performance profile: $profile"
if [[ -n $runner ]]; then
    [[ $save == 0 ]] || die "cannot combine --runner with --save-baseline"
    case $runner in
        none) ;;
        both|"$profile") save=1 ;;
        rocket-stock|rocket-patched)
            [[ $driver != rocket ]] || die "requested $runner but detected $profile" ;;
        rknpu) ;;
        *) die "invalid baseline target: $runner" ;;
    esac
    if [[ $save == 0 ]]; then
        state="$HOME/.local/state/freerknpu/$profile.tsv"
        [[ -f $state ]] || die "missing $state; dispatch hardware on the default branch with save_baseline=$profile"
        cp "$state" "$baseline" || exit 1
        sha256sum "$baseline" || exit 1
    fi
fi

step "clocks"
scripts/clock_check.sh || exit 1

dt_npu_hz() {
    od -An -tu4 --endian=big /proc/device-tree/npu@fdab0000/assigned-clock-rates 2>/dev/null | tr -d ' \n'
}

npu_clock_status() {
    local devfreq=/sys/class/devfreq/fdab0000.npu
    local param=/sys/module/rocket/parameters/rocket_npu_clk_hz
    local summary=/sys/kernel/debug/clk/clk_summary rate= dt=
    if [ -r "$devfreq/cur_freq" ]; then
        printf '  %-8s cur=%s max=%s\n' NPU "$(cat "$devfreq/cur_freq")" "$(cat "$devfreq/max_freq" 2>/dev/null)"
    elif [ -r "$param" ]; then
        printf '  %-8s requested=%s (rocket_npu_clk_hz)\n' NPU "$(cat "$param")"
    elif [ -r "$summary" ]; then
        rate=$(awk '
            $0 ~ /fdab0000\.npu/ && prev != "" { print prev_rate; exit }
            NF >= 5 && $5 ~ /^[0-9]+$/ {
                prev = $0; prev_rate = $5
                if ($1 ~ /npu/ && $1 !~ /(aclk|hclk|pclk|dsu|root|qos)/) {
                    print $5; exit
                }
            }
        ' "$summary")
        printf '  %-8s actual=%s\n' NPU "${rate:-unavailable}"
    else
        dt=$(dt_npu_hz)
        printf '  %-8s fixed-dt=%s (actual needs root)\n' NPU "${dt:-unavailable}"
    fi
}

bench_run() { # binary label driver mode logfile
    local bin=$1 label=$2 drv=$3 mode=$4 out=$5
    shift 5
    {
        printf '=== %s %s %s\n' "$(date -Is)" "$label" "$drv"
        npu_clock_status
    } >> "$out"
    if command -v taskset > /dev/null; then
        taskset -c 4-7 "$bin" --driver "$drv" --weight-mode "$mode" "$@" >> "$out" 2>&1
    else
        "$bin" --driver "$drv" --weight-mode "$mode" "$@" >> "$out" 2>&1
    fi
    local rc=$?
    npu_clock_status >> "$out"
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

baseline_field() { # header name
    printf '%s\n' "$1" | tr ' ' '\n' | sed -n "s/^$2=//p"
}

check_metadata() { # name baseline current
    local name=$1 baseline_value=$2 current_value=$3
    if [ -z "$baseline_value" ]; then
        note "  [!] baseline has no $name; rerun with --save-baseline"
        return 1
    fi
    if [ "$baseline_value" != "$current_value" ]; then
        note "  [!] baseline $name=$baseline_value, current $current_value; rerun with --save-baseline"
        return 1
    fi
}

perf_gate() { # rows baseline driver
    local rows_file=$1 baseline_file=$2 drv=$3
    [ -f "$baseline_file" ] || { note "  [!] no baseline: $baseline_file (run with --save-baseline to create one)"; return 1; }
    local header
    header=$(head -1 "$baseline_file")
    printf '%s\n' "$header" | grep -q "^# freerknpu-perf 4 $drv " \
        || { note "  [!] baseline format changed: rerun with --save-baseline"; return 1; }
    [ "$(baseline_field "$header" clocks)" = verified ] \
        || { note "  [!] baseline clocks are not verified: rerun with --save-baseline"; return 1; }
    check_metadata kernel "$(baseline_field "$header" kernel)" "$(uname -r)" || return 1
    check_metadata board "$(baseline_field "$header" board)" "$board" || return 1
    check_metadata "$module_key" "$(baseline_field "$header" "$module_key")" "$(baseline_field "$metadata" "$module_key")" || return 1
    check_metadata compiler "$(baseline_field "$header" compiler)" "$compiler" || return 1
    check_metadata compiler_version "$(baseline_field "$header" compiler_version)" "$(baseline_field "$metadata" compiler_version)" || return 1
    check_metadata cxx_flags "$(baseline_field "$header" cxx_flags)" "$(baseline_field "$metadata" cxx_flags)" || return 1
    check_metadata shared "$(baseline_field "$header" shared)" "$shared" || return 1
    check_metadata openmp "$(baseline_field "$header" openmp)" "$openmp" || return 1
    # Compare the configured NPU rate. The actual rate remains recorded for
    # diagnostics because thermal throttling can lower it.
    check_metadata npu_cfg_hz "$(baseline_field "$header" npu_cfg_hz)" "$npu_cfg_hz" || return 1
    check_metadata cpu_khz "$(baseline_field "$header" cpu_khz)" "$cpu_khz" || return 1
    check_metadata affinity "$(baseline_field "$header" affinity)" "$affinity" || return 1
    local failures="$build_dir/perf-$drv-failed.tsv" retry="$build_dir/bench-$drv-retry.log"
    local label m n k base mode sample i
    : > "$failures" || return 1
    : > "$retry" || return 1
    awk -v tol="$tolerance" -v failures="$failures" '
        NR == FNR { if ($1 !~ /^#/) base[$1" "$2" "$3" "$4] = $5; next }
        { key = $1" "$2" "$3" "$4
          if (key in base) {
              limit = base[key] * (1 + tol / 100)
              if ($5 + 0 > limit) {
                  printf "  [!] %s M=%s N=%s K=%s: %.1f us exceeds %.1f us (baseline %.1f, +%s%%)\n", $1, $2, $3, $4, $5, limit, base[key], tol
                  print key, base[key] >> failures
              }
              delete base[key]
          } else { print "  [!] missing baseline for", key; bad = 1 } }
        END {
            for (key in base) { print "  [!] missing result for", key; bad = 1 }
            exit bad
        }
    ' "$baseline_file" "$rows_file" || return 1
    if [ -s "$failures" ]; then
        scripts/clock_check.sh || return 1
        local failed=0
        while read -r label m n k base; do
            mode=unprepared
            if [[ $label == freerknpu-bench-prepared ]]; then mode=prepared; fi
            sample="$build_dir/bench-$drv-$mode-$m-$n-$k.log"
            : > "$sample" || return 1
            for ((i = 0; i < repeats; i++)); do
                bench_run "$bench" "$label" "$drv" "$mode" "$sample" --m "$m" --n "$n" --k "$k" || return 1
            done
            perf_rows "$sample" | awk -v key="$label $m $n $k" -v base="$base" -v tol="$tolerance" -v count="$repeats" '
                ($1" "$2" "$3" "$4) != key { bad = 1 }
                NR == 1 || $5 < low { low = $5 }
                END {
                    if (bad || NR != count) { print "Invalid retry coverage:", key; exit 1 }
                    ok = low <= base * (1 + tol / 100)
                    print "Retry:", key, low, "us", (ok ? "PASS" : "FAIL")
                    exit !ok
                }
            ' | tee -a "$retry" || failed=1
        done < "$failures"
        [ "$failed" = 0 ] || return 1
    fi
    note "  [ok] Matmul latency within allowed regression tolerance (${tolerance}%)."
}

step "benchmarks ($driver)"
: > "$log" || exit 1
for ((i = 0; i < repeats; i++)); do
    bench_run "$bench" freerknpu-bench "$driver" unprepared "$log" || {
        rc=$?
        [ "$rc" = 77 ] && note "[?] driver unavailable (exit 77), not verified"
        exit "$rc"
    }
    bench_run "$bench" freerknpu-bench-prepared "$driver" prepared "$log" || {
        rc=$?
        [ "$rc" = 77 ] && note "[?] driver unavailable (exit 77), not verified"
        exit "$rc"
    }
done
# Use the minimum latency per shape to reduce the impact of
# transient stalls on the performance regression gate.
perf_rows "$log" | sort -k1,1 -k2,2n -k3,3n -k4,4n -k5,5n \
    | awk -v logfile="$log" '
        NR % 3 == 1 { key = $1" "$2" "$3" "$4; low = $5; print; next }
        ($1" "$2" "$3" "$4) != key { exit 1 }
        NR % 3 == 2 { median = $5; next }
        { printf "# %s median_us=%s spread_us=%.2f\n", key, median, $5-low >> logfile }
        END { if (NR % 3) exit 1 }
    ' > "$rows" || die "expected three results per benchmark shape"
[ -s "$rows" ] || die "no benchmark rows"
expected_unprepared=$(sed -n 's/^\[bench\] mode=unprepared shapes=//p' "$log" | head -1)
expected_prepared=$(sed -n 's/^\[bench\] mode=prepared shapes=//p' "$log" | head -1)
actual_unprepared=$(awk '$1 == "freerknpu-bench"' "$rows" | wc -l)
actual_prepared=$(awk '$1 == "freerknpu-bench-prepared"' "$rows" | wc -l)
[ -n "$expected_unprepared" ] && [ -n "$expected_prepared" ] \
    || die "benchmark did not report shape coverage"
[ "$actual_unprepared" = "$expected_unprepared" ] \
    || die "incomplete unprepared coverage: parsed $actual_unprepared of $expected_unprepared"
[ "$actual_prepared" = "$expected_prepared" ] \
    || die "incomplete prepared coverage: parsed $actual_prepared of $expected_prepared"
note "  repeats: $repeats, log: $log"
note "  rows:    $rows"
note ""
note "  Minimum latency per shape:"
printf '  %-24s %4s %5s %5s %9s %8s\n' "mode" "M" "N" "K" "us" "GFLOPS"
awk '$1 !~ /^#/ && NF >= 5 { printf "  %-24s %4s %5s %5s %9s %8.1f\n", $1, $2, $3, $4, $5, 2 * $2 * $3 * $4 / $5 / 1e3 }' "$rows"
note ""

npu_cur_hz=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null ||
             awk '
                 $0 ~ /fdab0000\.npu/ && prev != "" { print prev_rate; exit }
                 NF >= 5 && $5 ~ /^[0-9]+$/ {
                     prev = $0; prev_rate = $5
                     if ($1 ~ /npu/ && $1 !~ /(aclk|hclk|pclk|dsu|root|qos)/) {
                         print $5; exit
                     }
                 }
             ' /sys/kernel/debug/clk/clk_summary 2>/dev/null || true)
npu_cfg_hz=$(cat /sys/class/devfreq/fdab0000.npu/max_freq 2>/dev/null ||
             cat /sys/module/rocket/parameters/rocket_npu_clk_hz 2>/dev/null ||
             dt_npu_hz || true)
cpu_khz=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null || true)
board=$(tr '\0' '\n' < /proc/device-tree/compatible 2>/dev/null | grep -m1 '^rockchip,rk3588' || true)
[ -n "$board" ] || board=unknown
if command -v taskset > /dev/null; then affinity=4-7; else affinity=none; fi
model=$(tr -d '\0' < /proc/device-tree/model | tr ' ' '_')
module_key=module_sha256
if [[ $profile == rocket-patched || ( $profile == rocket-stock && -e /sys/module/rocket/notes/.note.gnu.build-id ) ]]; then
    # modinfo resolves the installed module, which can differ from the one loaded by insmod.
    module_key=rocket_build_id
    module_sha=$(od -An -tx1 -v -j16 /sys/module/rocket/notes/.note.gnu.build-id | tr -d ' \n')
    [[ -n $module_sha ]] || die "loaded Rocket build ID unavailable"
    if [[ -e /sys/module/rocket/parameters/rocket_active_clk_hz ]]; then
        exec {rocket_fd}<>/dev/accel/accel0 || die "cannot open Rocket"
        npu_cur_hz=$(cat /sys/module/rocket/parameters/rocket_active_clk_hz)
        exec {rocket_fd}>&-
        [[ $npu_cur_hz = "$npu_cfg_hz" ]] || die "Rocket session rate changed"
    fi
else
    module=$(modinfo -n "$driver" 2>/dev/null)
    module_sha=$(sha256sum "$module" 2>/dev/null | cut -d' ' -f1)
fi
ddr=$(cat /sys/class/devfreq/dmc/cur_freq 2>/dev/null)
npu_dt=$(dt_npu_hz)
metadata="model=$model $module_key=${module_sha:-unknown} ddr_hz=${ddr:-unknown} npu_dt_hz=${npu_dt:-unknown}"
if [ -f "$build_dir/bench-build.txt" ]; then
    metadata="$metadata $(cat "$build_dir/bench-build.txt")"
fi
note "  $metadata" | tee -a "$log"

if [ "$save" = 1 ]; then
    mkdir -p "$(dirname "$baseline")" || exit 1
    commit=$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)
    if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
        commit=$commit-dirty
    fi
    { printf '# freerknpu-perf 4 %s %s kernel=%s board=%s compiler=%s shared=%s openmp=%s clocks=verified npu_cfg_hz=%s npu_cur_hz=%s cpu_khz=%s affinity=%s %s\n' \
        "$driver" "$commit" \
        "$(uname -r)" "$board" "$compiler" "$shared" "$openmp" \
        "${npu_cfg_hz:-unknown}" "${npu_cur_hz:-unknown}" "${cpu_khz:-unknown}" "$affinity" "$metadata"
      cat "$rows"; } > "$baseline.new" || exit 1
    mv "$baseline.new" "$baseline" || exit 1
    note "  [ok] baseline written: $baseline"
    if [[ -n $runner ]]; then
        echo "saved_profile=$profile" >> "${GITHUB_OUTPUT:?}" || exit 1
    fi
else
    perf_gate "$rows" "$baseline" "$driver" || exit 1
fi
