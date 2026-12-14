#!/usr/bin/env bash
# Run the optional FreeRKNPU M/N/K sweep and record benchmark metadata.
#
# Usage: scripts/bench_sweep.sh [options] [-- BENCH_OPTIONS...]
#   --driver rknpu|rocket     driver (default rknpu)
#   --binary PATH             benchmark binary (default build/freerknpu-bench)
#   --output PATH             CSV output (default freerknpu-sweep.csv)
#   --weight-mode MODE        prepared, unprepared or both (default both)
#   --repeats N               timed runs per shape (default 3)
#   --rknn                    also run the optional RKNN comparison
#
# Options after -- go to the benchmark executable, for example
#   -- --m 1,16,128 --n 256,1024 --k 256,1024
#
# Clocks must be verified; run sudo scripts/clock_pin.sh first.
# Exit codes: 0 passed, 1 failed, 2 usage, 77 driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

driver=rknpu
binary=build/freerknpu-bench
output=freerknpu-sweep.csv
weight_mode=both
repeats=3
rknn=0
pass=()

while [ $# -gt 0 ]; do
    case $1 in
        --driver) driver=${2:?}; shift 2 ;;
        --binary) binary=${2:?}; shift 2 ;;
        --output) output=${2:?}; shift 2 ;;
        --weight-mode) weight_mode=${2:?}; shift 2 ;;
        --repeats) repeats=${2:?}; shift 2 ;;
        --rknn) rknn=1; shift ;;
        --) shift; pass=("$@"); break ;;
        *) printf '[!] unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

for arg in "${pass[@]}"; do
    case $arg in
        --m|--n|--k) ;;
        --*) printf '[!] unsupported pass-through option: %s\n' "$arg" >&2; exit 2 ;;
    esac
done
if [ "$rknn" = 1 ] && [ "$weight_mode" != unprepared ]; then
    : "${RKNN_SDK_VERSION:?set the SDK release used to build the comparison}"
    : "${RKNN_RUNTIME_VERSION:?set the loaded librknnrt release}"
fi

case $driver in
    rknpu|rocket) ;;
    *) printf '[!] driver must be rknpu or rocket\n' >&2; exit 2 ;;
esac
case $weight_mode in
    prepared|unprepared|both) ;;
    *) printf '[!] weight mode must be prepared, unprepared or both\n' >&2; exit 2 ;;
esac
[[ $repeats =~ ^[1-9][0-9]*$ ]] || {
    printf '[!] repeats must be a positive integer\n' >&2
    exit 2
}
[ -x "$binary" ] || {
    printf '[!] missing %s; build with -DFREERKNPU_BUILD_EXAMPLES=ON\n' "$binary" >&2
    exit 1
}

if ! scripts/clock_check.sh; then
    printf '[!] Run sudo scripts/clock_pin.sh before the sweep.\n' >&2
    exit 1
fi

build_dir=$(dirname "$binary")
compiler=unknown
shared=unknown
openmp=unknown
cache=$build_dir/CMakeCache.txt
if [ -f "$cache" ]; then
    compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$cache")
    shared=$(sed -n 's/^BUILD_SHARED_LIBS:[^=]*=//p' "$cache")
    openmp=OFF
    if ldd "$binary" 2>/dev/null | grep -qE 'libgomp|libomp' || nm "$binary" 2>/dev/null | grep -q 'GOMP_'; then
        openmp=ON
    fi
fi

kernel=$(uname -r)
commit=$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
    commit=$commit-dirty
fi
# bench-build.txt records the commit the binary was configured from, so a
# sweep attributes its numbers to that build, not to the current checkout.
checkout=$commit
build_commit=$(tr ' ' '\n' < "$build_dir/bench-build.txt" 2>/dev/null | sed -n 's/^commit=//p' | head -1)
if [ -n "$build_commit" ]; then
    commit=$build_commit
    if [ "${build_commit%-dirty}" != "${checkout%-dirty}" ]; then
        printf '[!] binary built from %s but the checkout is %s; recording both\n' \
            "$build_commit" "$checkout" >&2
        stale=1
    fi
fi
binary_sha=$(sha256sum "$binary" 2>/dev/null | cut -d' ' -f1)
newest_source=$(git ls-files -z -- '*.c' '*.cpp' '*.h' CMakeLists.txt 2>/dev/null \
    | xargs -0 -r stat -c %Y 2>/dev/null | sort -n | tail -1)
binary_mtime=$(stat -c %Y "$binary" 2>/dev/null || true)
if [ -n "$newest_source" ] && [ -n "$binary_mtime" ] && [ "$newest_source" -gt "$binary_mtime" ]; then
    printf '[!] benchmark binary is older than the tracked sources; recording stale_build=1\n' >&2
    stale=1
fi
npu_hz=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null || true)
npu_dt=$(od -An -tu4 --endian=big /proc/device-tree/npu@fdab0000/assigned-clock-rates 2>/dev/null | tr -d ' \n')
npu_cfg=$(cat /sys/class/devfreq/fdab0000.npu/max_freq 2>/dev/null ||
          cat /sys/module/rocket/parameters/rocket_npu_clk_hz 2>/dev/null || echo "${npu_dt:-unknown}")
model=$(tr -d '\0' < /proc/device-tree/model | tr ' ' '_')
module=$(modinfo -n "$driver" 2>/dev/null)
module_sha=$(sha256sum "$module" 2>/dev/null | cut -d' ' -f1)
ddr=$(cat /sys/class/devfreq/dmc/cur_freq 2>/dev/null)
metadata="model=$model module_sha256=${module_sha:-unknown} ddr_hz=${ddr:-unknown} npu_cfg_hz=$npu_cfg npu_dt_hz=${npu_dt:-unknown}"
if [ -f "$build_dir/bench-build.txt" ]; then
    metadata="$metadata $(cat "$build_dir/bench-build.txt")"
fi
cpu_khz=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null || true)
if command -v taskset > /dev/null; then
    affinity=4-7
    run=(taskset -c 4-7)
else
    affinity=none
    run=()
fi

mkdir -p "$(dirname "$output")" || exit 1
tmp=$output.tmp
rknn_tmp=
trap 'rm -f -- "$tmp" "$rknn_tmp"' EXIT

args=(--driver "$driver" --sweep --weight-mode "$weight_mode" --output "$tmp" --repeats "$repeats")
args+=("${pass[@]}")
"${run[@]}" "$binary" "${args[@]}" || {
    rc=$?
    printf '[!] sweep failed (exit %s)\n' "$rc" >&2
    exit "$rc"
}

{
    printf '# freerknpu-sweep 1\n'
    printf '# %s\n' "$metadata"
    printf '# commit=%s checkout=%s stale_build=%s binary_sha256=%s kernel=%s driver=%s compiler=%s shared=%s openmp=%s clocks=verified npu_hz=%s cpu_khz=%s affinity=%s repeats=%s\n' \
        "$commit" "$checkout" "${stale:-0}" "${binary_sha:-unknown}" "$kernel" "$driver" "$compiler" "$shared" "$openmp" \
        "${npu_hz:-unknown}" "${cpu_khz:-unknown}" "$affinity" "$repeats"
    cat "$tmp"
} > "$output" || exit 1
rm -f "$tmp"
printf '[ok] sweep CSV: %s\n' "$output"

if [ "$rknn" = 1 ]; then
    if [ "$weight_mode" = unprepared ]; then
        printf '[?] RKNN comparison is prepared-only; skipped\n'
        exit 0
    fi
    rknn_bin=$build_dir/freerknpu-bench-rknn
    [ -x "$rknn_bin" ] || {
        printf '[!] missing %s; build with -DFREERKNPU_BUILD_RKNN=ON and the RKNN SDK\n' "$rknn_bin" >&2
        exit 1
    }
    rknn_csv=${output%.csv}.rknn.csv
    rknn_tmp=$rknn_csv.tmp
    rknn_args=(--output "$rknn_tmp" --repeats "$repeats")
    rknn_args+=("${pass[@]}")
    "${run[@]}" "$rknn_bin" "${rknn_args[@]}" || {
        rc=$?
        printf '[!] RKNN sweep failed (exit %s)\n' "$rc" >&2
        exit "$rc"
    }
    {
        printf '# freerknpu-sweep 1\n'
        printf '# %s sdk_version=%s runtime_version=%s\n' "$metadata" "$RKNN_SDK_VERSION" "$RKNN_RUNTIME_VERSION"
        printf '# commit=%s checkout=%s stale_build=%s binary_sha256=%s kernel=%s backend=rknn driver=rknnrt clocks=verified npu_hz=%s cpu_khz=%s affinity=%s repeats=%s\n' \
            "$commit" "$checkout" "${stale:-0}" "$(sha256sum "$rknn_bin" | cut -d' ' -f1)" "$kernel" \
            "${npu_hz:-unknown}" "${cpu_khz:-unknown}" "$affinity" "$repeats"
        cat "$rknn_tmp"
    } > "$rknn_csv" || exit 1
    printf '[ok] RKNN CSV: %s\n' "$rknn_csv"
fi
