#!/usr/bin/env bash
# Build a pinned allbilly/llama.cpp fork against the current FreeRKNPU install
# and run the downstream FreeRKNPU smoke tests.
#
# Usage: scripts/ci_llamacpp.sh [--driver rknpu|rocket] [--model PATH] [--llama-dir PATH] [--build-only] [--skip-build] [--cpu-only|--paired]
#   --driver rknpu|rocket  driver for test-backend-ops and the model run
#   --model PATH           F16 GGUF for the inference smoke (required unless --build-only)
#   --llama-dir PATH       existing llama.cpp checkout at the pinned commit
#   --build-only           compile the fork and test-backend-ops; run no hardware test
#   --skip-build           use the existing FreeRKNPU install; skip its build and tests
#   --cpu-only             build with GGML_FREERKNPU=OFF and run the CPU llama-bench
#   --paired               build CPU and compare with the preceding integration build
#
# The llama.cpp commit is pinned below. The backend supports F16 weights only;
# Q8_0 models do not offload to the NPU.
#
# This script is independent of ci_build.sh and the unit tests.
# Exit codes: 0 passed, 1 failed, 2 usage, 77 driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

llama_repo=https://github.com/allbilly/llama.cpp
llama_branch=freerknpu
llama_commit=38c0618d879630ad105f0eb792e9e114df7a89d7
expected_mul_mat=86
llama_build=$PWD/.ci/llama-build
llama_build_cpu=$PWD/.ci/llama-build-cpu
prefix=$PWD/.ci/build/install

driver=rknpu
model=
llama_dir=
build_only=0
skip_build=0
cpu_only=0
paired=0

note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { printf '\n[llama] %s\n' "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        --driver) driver=${2:?}; shift 2 ;;
        --model) model=${2:?}; shift 2 ;;
        --llama-dir) llama_dir=${2:?}; shift 2 ;;
        --build-only) build_only=1; shift ;;
        --skip-build) skip_build=1; shift ;;
        --cpu-only) cpu_only=1; shift ;;
        --paired) paired=1; shift ;;
        *) die "unknown option: $1" ;;
    esac
done

case $driver in
    rknpu|rocket) ;;
    *) die "driver must be rknpu or rocket" ;;
esac
if [ "$build_only" = 0 ]; then
    [ -n "$model" ] || die "pass --model PATH for an F16 GGUF, or --build-only"
    [ -f "$model" ] || die "missing model: $model"
fi
if [ "$skip_build" = 1 ] && [ "$build_only" = 1 ]; then
    die "--skip-build cannot be combined with --build-only"
fi
if [ "$paired" = 1 ]; then
    [ "$cpu_only" = 0 ] && [ "$build_only" = 0 ] || die "--paired requires a separate benchmark run"
    cpu_only=1
fi
if [ "$cpu_only" = 1 ] && [ "$build_only" = 1 ]; then
    die "--cpu-only cannot be combined with --build-only"
fi

mkdir -p .ci || exit 1
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

if [ "$cpu_only" = 0 ]; then
    step "FreeRKNPU build"
    if [ "$skip_build" = 1 ]; then
        [ -e "$prefix/lib/libfreerknpu.so" ] || [ -e "$prefix/lib/libfreerknpu.a" ] \
            || die "missing FreeRKNPU install: $prefix (run scripts/ci_build.sh first)"
        note "  [ok] using existing install"
    else
        scripts/ci_build.sh || exit 1

        if [ "$build_only" = 0 ]; then
            step "driver check ($driver)"
            driver_log=.ci/llama-driver-$driver.log
            .ci/build/test-matmul "$driver" > "$driver_log" 2>&1
            rc=$?
            case $rc in
                0) note "  [ok] $driver: passed" ;;
                77) note "  [?] $driver: unavailable (exit 77), not verified"; exit 77 ;;
                *) note "  [!] $driver: failed (exit $rc), see $driver_log"; exit 1 ;;
            esac
        fi
    fi
fi

step "llama.cpp $llama_commit"
if [ -n "$llama_dir" ]; then
    [ -d "$llama_dir/.git" ] || die "missing llama checkout: $llama_dir"
    llama_dir=$(cd "$llama_dir" && pwd) || die "cannot resolve $llama_dir"
    head=$(git -C "$llama_dir" rev-parse HEAD 2>/dev/null) || die "cannot read $llama_dir"
    [ "$head" = "$llama_commit" ] || die "$llama_dir is at $head, expected $llama_commit"
else
    llama_dir=$PWD/.ci/llama.cpp
    if [ ! -d "$llama_dir/.git" ]; then
        mkdir -p "$llama_dir" || exit 1
        git -C "$llama_dir" init -q || exit 1
        git -C "$llama_dir" remote add origin "$llama_repo" || exit 1
    fi
    if ! git -C "$llama_dir" fetch -q --depth 1 origin "$llama_commit"; then
        git -C "$llama_dir" fetch -q --depth 1 origin "$llama_branch" \
            || die "cannot fetch $llama_repo at $llama_commit"
    fi
    git -C "$llama_dir" checkout -q --detach "$llama_commit" || die "cannot check out $llama_commit"
fi
changes=$(git -C "$llama_dir" status --porcelain --untracked-files=normal) || die "cannot check llama.cpp tree"
[ -z "$changes" ] || die "dirty llama.cpp checkout: $llama_dir"

if [ "$cpu_only" = 0 ]; then
    runtime=$(sed -nE 's/^project\(freerknpu +VERSION +([0-9.]+).*/\1/p' CMakeLists.txt)
    adapter=$(sed -nE 's/^find_package\(freerknpu +([0-9.]+) +EXACT .*/\1/p' \
        "$llama_dir/ggml/src/ggml-freerknpu/CMakeLists.txt")
    [ -n "$runtime" ] && [ "$runtime" = "$adapter" ] \
        || die "freerknpu ${runtime:-unknown} does not match llama.cpp $llama_commit (requires ${adapter:-unknown} EXACT)"
fi

json_value() { # key, json text
    local value
    value=$(grep -m1 -o "\"$1\": *[^,}]*" <<< "$2") || return 1
    tr -d ' \t"[]' <<< "${value#*:}"
}

bench_sample() {
    local backend=$1 p=$2 n=$3 build=$llama_build layers=99 flag=ON
    local temp peak attempt file output value avg stddev
    local -a device=(-dev FreeRKNPU)
    if [ "$backend" = CPU ]; then
        build=$llama_build_cpu
        layers=0
        flag=OFF
        device=()
    fi
    grep -Fxq "GGML_FREERKNPU:BOOL=$flag" "$build/CMakeCache.txt" || return 1
    for attempt in {1..60}; do
        sleep 2
        peak=0
        for file in /sys/class/thermal/thermal_zone*/temp; do
            read -r temp < "$file" || return 1
            [[ $temp =~ ^[0-9]+$ ]] || return 1
            (( temp > peak )) && peak=$temp
        done
        (( peak <= 65000 )) && break
    done
    (( peak <= 65000 )) || { echo "Board still above 65 C" >&2; return 1; }
    local -a cmd=(taskset -c 4-7 "$build/bin/llama-bench" -m "$model" -p "$p" -n "$n"
                  -r 1 -t 4 -fa 1 -o json -ngl "$layers" "${device[@]}")
    printf 'GGML_FREERKNPU=%s start_mC=%s %s\n' "$flag" "$peak" "${cmd[*]}" >> "$log"
    scripts/clock_check.sh >> "$log" || return 1
    output=$(FREERKNPU_DRIVER="$driver" LD_LIBRARY_PATH="$prefix/lib:$build/bin" "${cmd[@]}") || return 1
    printf '%s\n' "$output" >> "$log"
    scripts/clock_check.sh >> "$log" || return 1
    [ "$(grep -c '"avg_ns"' <<< "$output")" = 1 ] || return 1
    value=$(json_value build_commit "$output") || return 1
    [[ ${#value} -ge 7 && $llama_commit == "$value"* ]] || return 1
    [ "$(json_value backends "$output")" = "$backend" ] || return 1
    [ "$(json_value n_gpu_layers "$output")" = "$layers" ] || return 1
    [ "$(json_value n_threads "$output")" = 4 ] || return 1
    [ "$(json_value n_prompt "$output")" = "$p" ] || return 1
    [ "$(json_value n_gen "$output")" = "$n" ] || return 1
    value=$(json_value flash_attn "$output") || return 1
    [ "$value" = 1 ] || [ "$value" = true ] || return 1
    [ "$backend" = CPU ] || [ "$(json_value devices "$output")" = FreeRKNPU ] || return 1
    avg=$(json_value avg_ns "$output") || return 1
    stddev=$(json_value stddev_ns "$output") || return 1
    awk -v a="$avg" -v s="$stddev" 'BEGIN { exit !(a > 0 && s == 0) }' || return 1
    awk -v t="$((p + n))" -v a="$avg" 'BEGIN { printf "%.4f\n", t * 1e9 / a }'
}

paired_bench() {
    local log=.ci/llama-paired.log test p n trial backend rate summary stats
    local -a order
    local -A rates
    git rev-parse HEAD > "$log" || exit 1
    printf '%s %s\n' "$llama_commit" "$driver" >> "$log"
    sha256sum "$model" >> "$log" || exit 1
    summary="### ${model##*/} ($driver)

llama-bench, tokens/s, median (range) of five runs per build

| Test | FreeRKNPU | CPU-only |
|---|---:|---:|"
    for test in pp512 tg128; do
        if [ "$test" = pp512 ]; then p=512; n=0; else p=0; n=128; fi
        rates=()
        for trial in {1..5}; do
            order=(FreeRKNPU CPU)
            (( trial % 2 == 0 )) && order=(CPU FreeRKNPU)
            for backend in "${order[@]}"; do
                note "  $test $trial/5 $backend"
                rate=$(bench_sample "$backend" "$p" "$n") || die "invalid $backend $test run; see $log"
                rates[$backend]+="$rate"$'\n'
            done
        done
        summary+=$'\n'"| $test |"
        for backend in FreeRKNPU CPU; do
            stats=$(printf '%s' "${rates[$backend]}" | LC_ALL=C sort -n |
                LC_ALL=C awk 'NR==1 {lo=$1} NR==3 {mid=$1}
                    END {if (NR!=5) exit 1; printf "%.2f (%.2f-%.2f)", mid, lo, $1}') || exit 1
            summary+=" $stats |"
        done
    done
    printf '%s\n' "$summary" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" || exit 1
}

if [ "$cpu_only" = 1 ]; then
    bench_value() { # test name
        awk -F'|' -v test="$1" '
            $0 ~ ("\\| *" test " *\\|") && $0 ~ "\\| *CPU *\\|" {
                split($(NF-1), a, "±");
                gsub(/[ \t]/, "", a[1]);
                print a[1];
                exit
            }' "$cpu_log"
    }

    if [ -f "$llama_build_cpu/CMakeCache.txt" ] && \
        ! grep -qF "CMAKE_HOME_DIRECTORY:INTERNAL=$llama_dir" "$llama_build_cpu/CMakeCache.txt"; then
        rm -rf "$llama_build_cpu"
    fi
    step "CPU-only build"
    cmake -S "$llama_dir" -B "$llama_build_cpu" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_FREERKNPU=OFF -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF \
        > .ci/llama-cpu-configure.log 2>&1 \
        || { tail -20 .ci/llama-cpu-configure.log; exit 1; }
    cmake --build "$llama_build_cpu" --target test-backend-ops llama-bench -j "$jobs" \
        > .ci/llama-cpu-build.log 2>&1 \
        || { tail -20 .ci/llama-cpu-build.log; exit 1; }
    note "  [ok] built with GGML_FREERKNPU=OFF"

    step "CPU-only test-backend-ops"
    cpu_ops_log=.ci/llama-test-backend-ops-cpu.log
    "$llama_build_cpu/bin/test-backend-ops" test -b CPU -o MUL_MAT > "$cpu_ops_log" 2>&1
    rc=$?
    if [ "$rc" != 0 ] || ! grep -q 'MUL_MAT.*OK' "$cpu_ops_log"; then
        tail -20 "$cpu_ops_log"
        die "CPU test-backend-ops failed (exit $rc)"
    fi
    note "  [ok] CPU MUL_MAT"

    if [ "$paired" = 1 ]; then
        paired_bench
        exit 0
    fi

    step "CPU-only llama-bench"
    cpu_log=.ci/llama-bench-cpu.log
    bench_cmd=("$llama_build_cpu/bin/llama-bench" -m "$model" -p 512 -n 128 -r 3 -t 4)
    if command -v taskset > /dev/null; then
        bench_cmd=(taskset -c 4-7 "${bench_cmd[@]}")
    fi
    "${bench_cmd[@]}" > "$cpu_log" 2>&1
    rc=$?
    if [ "$rc" != 0 ]; then
        tail -20 "$cpu_log"
        die "CPU llama-bench failed (exit $rc)"
    fi
    if grep -q 'FreeRKNPU' "$cpu_log"; then
        tail -20 "$cpu_log"
        die "CPU bench used FreeRKNPU"
    fi
    cpu_pp=$(bench_value pp512)
    cpu_tg=$(bench_value tg128)
    if [ -z "$cpu_pp" ] || [ -z "$cpu_tg" ]; then
        tail -20 "$cpu_log"
        die "no CPU pp512/tg128 rows in $cpu_log"
    fi
    awk -v a="$cpu_pp" -v b="$cpu_tg" 'BEGIN { exit !(a > 0 && b > 0) }' \
        || die "CPU bench reported zero throughput (pp512=$cpu_pp tg128=$cpu_tg)"
    note "  pp512  $cpu_pp t/s"
    note "  tg128  $cpu_tg t/s"
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            printf '### CPU-only llama-bench\n\n```text\n'
            printf 'pp512  %s t/s\ntg128  %s t/s\n' "$cpu_pp" "$cpu_tg"
            printf '```\n'
        } >> "$GITHUB_STEP_SUMMARY"
    fi
    note "  [ok] CPU-only bench complete"
    exit 0
fi

if [ -f "$llama_build/CMakeCache.txt" ] && \
    ! grep -qF "CMAKE_HOME_DIRECTORY:INTERNAL=$llama_dir" "$llama_build/CMakeCache.txt"; then
    # Switching between --llama-dir and the default clone invalidates the cache.
    rm -rf "$llama_build"
fi
cmake -S "$llama_dir" -B "$llama_build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREERKNPU=ON -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF \
    -DCMAKE_PREFIX_PATH="$prefix" > .ci/llama-configure.log 2>&1 \
    || { tail -20 .ci/llama-configure.log; exit 1; }
cmake --build "$llama_build" --target test-backend-ops llama-cli llama-bench -j "$jobs" > .ci/llama-build.log 2>&1 \
    || { tail -20 .ci/llama-build.log; exit 1; }
note "  [ok] built"

if [ "$build_only" = 1 ]; then
    note "  [ok] build-only complete"
    exit 0
fi

step "test-backend-ops"
backend_log=.ci/llama-test-backend-ops.log
LD_LIBRARY_PATH="$prefix/lib:$llama_build/bin" FREERKNPU_DRIVER="$driver" \
    "$llama_build/bin/test-backend-ops" test -b FreeRKNPU -o MUL_MAT > "$backend_log" 2>&1
rc=$?
passes=$(grep -c 'MUL_MAT.*OK' "$backend_log")
if [ "$rc" != 0 ] || [ "$passes" -lt "$expected_mul_mat" ] \
    || ! grep -qE 'Backend FreeRKNPU:.*OK' "$backend_log"; then
    tail -20 "$backend_log"
    die "test-backend-ops failed (exit $rc, $passes MUL_MAT cases passed; expected at least $expected_mul_mat)"
fi
note "  [ok] FreeRKNPU MUL_MAT ($passes cases)"

step "dynamic backend loading"
dl_build=$PWD/.ci/llama-build-dl
cmake -S "$llama_dir" -B "$dl_build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREERKNPU=ON -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH="$prefix" \
    > .ci/llama-dl-configure.log 2>&1 \
    || { tail -20 .ci/llama-dl-configure.log; exit 1; }
cmake --build "$dl_build" --target ggml-freerknpu ggml-cpu test-backend-ops -j "$jobs" \
    > .ci/llama-dl-build.log 2>&1 \
    || { tail -20 .ci/llama-dl-build.log; exit 1; }
dl_log=.ci/llama-dl-ops.log
LD_LIBRARY_PATH="$prefix/lib:$dl_build/bin" FREERKNPU_DRIVER="$driver" \
    "$dl_build/bin/test-backend-ops" test -b FreeRKNPU -o MUL_MAT > "$dl_log" 2>&1 \
    || { tail -20 "$dl_log"; exit 1; }
grep -q 'loaded FreeRKNPU backend' "$dl_log" && grep -q 'MUL_MAT.*OK' "$dl_log" \
    && grep -q 'Backend FreeRKNPU:.*OK' "$dl_log" \
    || { tail -20 "$dl_log"; die "dynamic FreeRKNPU did not load and execute MUL_MAT"; }

step "model smoke"
model_log=.ci/llama-model.log
GGML_SCHED_DEBUG=2 LD_LIBRARY_PATH="$prefix/lib:$llama_build/bin" FREERKNPU_DRIVER="$driver" \
    "$llama_build/bin/llama-cli" -v -m "$model" -dev FreeRKNPU -ngl 99 \
    -p "Hello" -n 8 --no-display-prompt -st > "$model_log" 2>&1
rc=$?
if [ "$rc" != 0 ]; then
    tail -20 "$model_log"
    die "model smoke failed (exit $rc)"
fi
grep -q '"ftype":"F16"' "$model_log" \
    || { tail -5 "$model_log"; die "model must use F16 weights"; }
grep -q 'using device FreeRKNPU' "$model_log" \
    || { tail -5 "$model_log"; die "model did not select FreeRKNPU"; }
grep -q 'assigned to device FreeRKNPU' "$model_log" \
    || { tail -5 "$model_log"; die "model did not offload layers"; }
note "  [ok] F16 inference used FreeRKNPU"

if ! grep -q 'print_timing:.*prompt eval time' "$model_log" \
    || ! grep -qE 'print_timing:.*\| +eval time' "$model_log"; then
    die "no throughput report in $model_log"
fi
note "  [ok] llama.cpp integration complete"
