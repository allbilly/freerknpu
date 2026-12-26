#!/usr/bin/env bash
# Build the allbilly/llama.cpp fork against the current FreeRKNPU install
# and run the downstream FreeRKNPU smoke tests.
#
# Usage: scripts/ci_llamacpp.sh [--driver rknpu|rocket] [--model PATH] [--llama-dir PATH] [--build-only|--ops-only] [--skip-build] [--cpu-only|--paired]
#   --driver rknpu|rocket  driver for test-backend-ops and the model run
#   --model PATH           F16 GGUF for the inference smoke
#   --llama-dir PATH       existing llama.cpp checkout at the selected commit
#   --build-only           compile the fork and test-backend-ops; run no hardware test
#   --ops-only             run just the baseline adapter's FreeRKNPU MUL_MAT tests
#   --skip-build           use the existing FreeRKNPU install; skip its build and tests
#   --cpu-only             build with GGML_FREERKNPU=OFF and run the CPU llama-bench
#   --paired               run integration and compare CPU and FreeRKNPU plugins
#
# Set LLAMA_COMMIT to a full SHA to override the freerknpu branch tip.
# The backend supports F16 weights only;
# Q8_0 models do not offload to the NPU.
#
# This script is independent of ci_build.sh and the unit tests.
# Exit codes: 0 passed, 1 failed, 2 usage, 77 driver unavailable.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
source scripts/board_lock.sh
source scripts/ci_profile.sh || exit 1

llama_repo=https://github.com/allbilly/llama.cpp
llama_branch=freerknpu
expected_mul_mat=86
llama_build=$PWD/.ci/llama-build
llama_build_cpu=$PWD/.ci/llama-build-cpu
prefix=$PWD/.ci/build/install

driver=rknpu
model=
llama_dir=
build_only=0
ops_only=0
log_base=.ci/llama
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
        --ops-only) ops_only=1; shift ;;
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
if [ "$ops_only" = 1 ]; then
    (( build_only || paired || cpu_only )) && die "--ops-only requires a standalone adapter run"
    llama_build=$PWD/.ci/llama-build-baseline
    log_base=.ci/llama-baseline
elif [ "$build_only" = 0 ]; then
    [ -n "$model" ] || die "pass --model PATH for an F16 GGUF, or --build-only"
    [ -f "$model" ] || die "missing model: $model"
fi
if [ "$skip_build" = 1 ] && [ "$build_only" = 1 ]; then
    die "--skip-build cannot be combined with --build-only"
fi
if [ "$paired" = 1 ]; then
    [ "$cpu_only" = 0 ] && [ "$build_only" = 0 ] || die "--paired requires an integration run"
fi
if [ "$cpu_only" = 1 ] && [ "$build_only" = 1 ]; then
    die "--cpu-only cannot be combined with --build-only"
fi

mkdir -p .ci || exit 1
if [[ ${GITHUB_ACTIONS:-} == true && $build_only == 0 && -z ${LLAMA_COMMIT:-} ]]; then
    die "hardware CI requires the llama.cpp SHA selected before approval"
fi
if [[ ${LLAMA_COMMIT+x} ]]; then
    llama_commit=$LLAMA_COMMIT
else
    ref=$(git ls-remote --exit-code "$llama_repo" "refs/heads/$llama_branch") \
        || die "cannot resolve $llama_repo $llama_branch"
    llama_commit=${ref%%$'\t'*}
fi
[[ $llama_commit =~ ^[0-9a-f]{40}$ ]] || die "expected a full llama.cpp commit SHA"
printf '%s\n' "$llama_commit" > "$log_base-revision.log" || exit 1
note "llama.cpp revision: $llama_commit"
provider=
case "$llama_commit" in
    3688d7f62ea1a9aaa145dc78fa22491c15787018|a55757ee7068815f187bf5fb66b0aaed17d273d5)
        provider=$PWD/cmake/test-legacy-adapter.cmake ;;
esac
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

if [ "$cpu_only" = 0 ]; then
    cmake --help-variable CMAKE_PROJECT_TOP_LEVEL_INCLUDES >/dev/null 2>&1 \
        || die "CMake 3.24+ is required for the frozen adapter dependency provider"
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
    [ -e "$llama_dir/.git" ] || die "missing llama checkout: $llama_dir"
    llama_dir=$(cd "$llama_dir" && pwd) || die "cannot resolve $llama_dir"
else
    llama_dir=$PWD/$log_base.cpp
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
head=$(git -C "$llama_dir" rev-parse HEAD) || die "cannot read $llama_dir"
[ "$head" = "$llama_commit" ] || die "$llama_dir is at $head, expected $llama_commit"
changes=$(git -C "$llama_dir" status --porcelain --untracked-files=normal) || die "cannot check llama.cpp tree"
[ -z "$changes" ] || die "dirty llama.cpp checkout: $llama_dir"

verify_runtime() {
    local build=$1 binary=$2 log=$3 linked
    grep -Fxq "freerknpu_DIR:PATH=$prefix/lib/cmake/freerknpu" "$build/CMakeCache.txt" \
        || die "CMake did not select the current FreeRKNPU install"
    LD_LIBRARY_PATH="$prefix/lib:$build/bin" ldd "$binary" > "$log" || die "cannot inspect $binary"
    linked=$(awk '$1 ~ /^libfreerknpu\.so(\.|$)/ {print $3}' "$log")
    [[ -n $linked && $linked -ef $prefix/lib/libfreerknpu.so ]] \
        || die "$binary did not load $prefix/lib/libfreerknpu.so (see $log)"
}

json_value() { # key, json text
    local value
    value=$(grep -m1 -o "\"$1\": *[^,}]*" <<< "$2") || return 1
    tr -d ' \t"[]' <<< "${value#*:}"
}

cool_board() {
    local limit=$1 attempt peak temp file
    for attempt in {1..60}; do
        peak=0
        for file in /sys/class/thermal/thermal_zone*/temp; do
            read -r temp < "$file" && [[ $temp =~ ^[0-9]+$ ]] || die "invalid temperature in $file"
            (( temp > peak )) && peak=$temp
        done
        if (( peak <= limit )); then
            printf 'start_mC=%s\n' "$peak" >> "$log"
            return 0
        fi
        sleep 2
    done
    die "board still at $peak mC, expected <= $limit mC"
}

log_rocket_irqs() {
    [ "$driver" = rocket ] || return 0
    printf 'Rocket IRQs %s sample:\n' "$1" >> "$log"
    grep -Ei 'fda[bcd]0000\.npu' /proc/interrupts >> "$log" 2>/dev/null || echo 'unavailable' >> "$log"
}

log_host_load() {
    local running
    running=$(awk '/^procs_running / {print $2}' /proc/stat)
    echo "Runnable tasks: $running; load: $(cat /proc/loadavg)"
    if (( running > 4 )); then
        echo "::warning::Potential benchmark interference: $running runnable tasks before sample" >&2
    fi
}

greedy_parity() {
    local bin=$dl_build/bin lib=$prefix/lib:$dl_build/bin device dir log
    LD_LIBRARY_PATH="$lib" "${CXX:-c++}" -std=c++17 -I"$llama_dir/include" -I"$llama_dir/ggml/include" \
        tests/ggml-consumer/greedy.cpp -L"$bin" -lllama -lggml -o "$dl_build/greedy" || die "greedy build failed"
    for device in CPU FreeRKNPU; do
        dir=$bin
        if [[ $device == CPU ]]; then dir=$dl_build/cpu-only; fi
        log=.ci/llama-greedy-$device.log
        FREERKNPU_DRIVER="$driver" FREERKNPU_PROFILE=1 FREERKNPU_FORCE_MATMUL=1 LD_LIBRARY_PATH="$lib" \
            taskset -c 4-7 "$dl_build/greedy" "$dir" "$model" "$device" \
            > ".ci/llama-greedy-$device-ids.log" 2>"$log" || { tail -20 "$log"; die "$device greedy decoding failed"; }
        if [[ $device == FreeRKNPU ]]; then
            check_profile "$log" "$driver" npu || die "missing greedy NPU submissions"
        elif grep -q 'FreeRKNPU: driver=' "$log"; then
            die "unexpected NPU in greedy CPU control"
        fi
    done
    local quality=${GITHUB_STEP_SUMMARY:-/dev/null}
    if [[ -n ${REPORT_DIR:-} ]]; then quality=$REPORT_DIR/quality; fi
    python3 scripts/ci_quality.py parity .ci/llama-greedy-{CPU,FreeRKNPU}-ids.log \
        | tee -a "$quality" || die "greedy token parity failed"
}

bench_sample() {
    local backend=$1 p=$2 n=$3 bin=$dl_build/bin layers=99 device=FreeRKNPU
    local limit output field value avg strict=1 force=${4:-0} expected=${5:-npu}
    local stderr=.ci/llama-bench-$backend-$p-$n-$force.log
    if [ "$backend" = CPU ]; then
        bin=$cpu_bin
        layers=0
        device=none
        strict=0
    fi
    local -a cmd=(taskset -c 4-7 "$bin/llama-bench" -m "$model" -p "$p" -n "$n"
                  -r 1 -t 4 -fa 1 -o json -ngl "$layers" -dev "$device")
    printf 'FREERKNPU_DRIVER=%s FREERKNPU_FORCE_MATMUL=%s %s\n' "$driver" "$force" "${cmd[*]}" >> "$log"
    for limit in 63000 61000; do
        cool_board "$limit"
        log_host_load >> "$log"
        if [ "$strict" = 1 ]; then
            scripts/clock_check.sh 2>&1 | tee -a "$log" >&2 || die "clock check failed before $backend"
        else
            if ! scripts/clock_check.sh 2>&1 | tee -a "$log" >&2; then
                printf 'note: clocks not pinned before %s sample\n' "$backend" >> "$log"
                : > .ci/llama-cpu-limited
            fi
        fi
        log_rocket_irqs before
        output=$(FREERKNPU_PROFILE=1 FREERKNPU_FORCE_MATMUL="$force" FREERKNPU_DRIVER="$driver" \
            LD_LIBRARY_PATH="$prefix/lib:$dl_build/bin" "${cmd[@]}" 2>"$stderr") \
            || { tail -20 "$stderr" >&2; die "$backend llama-bench failed"; }
        log_rocket_irqs after
        cat "$stderr" >> "$log"
        if [ "$backend" = FreeRKNPU ]; then
            check_profile "$stderr" "$driver" "$expected" || die "expected $expected execution; see $stderr"
        elif grep -q 'FreeRKNPU: driver=' "$stderr"; then
            die "unexpected FreeRKNPU device in CPU-only sample"
        fi
        printf '%s\n' "$output" >> "$log"
        if [ "$strict" = 0 ]; then
            # The RK3588 cpufreq cooling devices can cap the CPU during this
            # sample. The rate is still comparable but is not a pinned run.
            printf 'CPU clocks after sample:\n' >> "$log"
            for cpu in 0 4 6; do
                printf 'policy%s max=%s cur=%s\n' "$cpu" \
                    "$(cat "/sys/devices/system/cpu/cpufreq/policy$cpu/scaling_max_freq")" \
                    "$(cat "/sys/devices/system/cpu/cpufreq/policy$cpu/scaling_cur_freq")" >> "$log"
            done
            if scripts/clock_check.sh 2>&1 | tee -a "$log" >&2; then
                break
            fi
            printf 'note: CPU sample was thermally limited\n' | tee -a "$log" >&2
            : > .ci/llama-cpu-limited
            break
        fi
        if scripts/clock_check.sh 2>&1 | tee -a "$log" >&2; then break; fi
        [ "$limit" = 63000 ] || die "clock check failed after $backend retry"
        echo "Discarding $backend sample after clock change; cooling and retrying once" | tee -a "$log" >&2
    done
    [ "$(grep -o '"avg_ns"' <<< "$output" | wc -l)" = 1 ] || die "expected one llama-bench row"
    value=$(json_value build_commit "$output")
    [[ ${#value} -ge 7 && $llama_commit == "$value"* ]] || die "build_commit=$value expected $llama_commit"
    for field in backends="$backend" devices="$device" n_gpu_layers="$layers" n_threads=4 \
                 n_prompt="$p" n_gen="$n" flash_attn=1 stddev_ns=0; do
        value=$(json_value "${field%%=*}" "$output")
        [ "$field" = "flash_attn=1" ] && [ "$value" = true ] && continue
        [ "$value" = "${field#*=}" ] || die "expected $field, got ${value:-missing}"
    done
    avg=$(json_value avg_ns "$output")
    [[ $avg =~ ^[1-9][0-9]*$ ]] || die "expected positive avg_ns, got ${avg:-missing}"
    LC_ALL=C awk -v t="$((p + n))" -v a="$avg" 'BEGIN { printf "%.2f\n", t * 1e9 / a }'
}

paired_bench() {
    local log=.ci/llama-paired.log summary support target
    local rounds=${BENCH_ROUNDS:-1} round rates=.ci/llama-rates.log pp pp_cpu tg_host tg_npu tg_cpu
    [[ $rounds == 1 || $rounds == 3 ]] || die "expected one or three benchmark rounds"
    local sync_total=0 fallback_total=0
    local cpu_force=cpu npu_force=1 default= mode
    local cpu_bin=$dl_build/cpu-only cpu_ops_log=.ci/llama-test-backend-ops-cpu.log
    # ggml discovers plugins beside the executable. Give CPU its own directory.
    mkdir -p "$cpu_bin" || exit 1
    cp "$dl_build/bin/"{test-backend-ops,llama-bench,libggml-cpu.so} "$cpu_bin/" || exit 1
    if ! LD_LIBRARY_PATH="$dl_build/bin" "$cpu_bin/test-backend-ops" test -b CPU -o MUL_MAT \
        -p 'type_a=f16,type_b=f32,' > "$cpu_ops_log" 2>&1 \
        || ! grep -q 'MUL_MAT.*OK' "$cpu_ops_log" || ! grep -q 'Backend CPU:.*OK' "$cpu_ops_log"; then
        tail -20 "$cpu_ops_log"
        die "CPU F16 MUL_MAT failed"
    fi
    note "  [ok] CPU F16 MUL_MAT"
    rm -f .ci/llama-cpu-limited
    git rev-parse HEAD > "$log" || exit 1
    printf '%s %s\n' "$llama_commit" "$driver" >> "$log"
    if [ "$driver" = rocket ]; then
        printf 'FREERKNPU_ROCKET_CORES=%s\n' "${FREERKNPU_ROCKET_CORES:-3}" >> "$log"
    fi
    grep -Fx 'GGML_BACKEND_DL:BOOL=ON' "$dl_build/CMakeCache.txt" >> "$log" || die "expected dynamic build"
    grep -Fx 'GGML_FREERKNPU:BOOL=ON' "$dl_build/CMakeCache.txt" >> "$log" || die "missing FreeRKNPU"
    sha256sum "$model" >> "$log" || exit 1
    summary=$'\n'"### ${model##*/} ($driver)"
    # Ask the loaded adapter which policy is the default. Run that sample
    # without forcing it, then verify actual submissions in bench_sample.
    for mode in 0 cpu 1; do
        support=$(FREERKNPU_FORCE_MATMUL="$mode" FREERKNPU_DRIVER="$driver" LD_LIBRARY_PATH="$prefix/lib:$dl_build/bin" \
            "$dl_build/bin/test-backend-ops" support -b FreeRKNPU -o MUL_MAT \
            -p 'type_a=f16,type_b=f32,m=1,n=1,k=1,' --output csv) || die "$driver policy check failed"
        printf 'FREERKNPU_FORCE_MATMUL=%s\n%s\n' "$mode" "$support" >> "$log"
        target=$(sed -n 's/^"FreeRKNPU","MUL_MAT",.*,"support","\([01]\)",.*/\1/p' <<< "$support" | sort -u)
        case "$mode:$target" in
            0:1) default=NPU; npu_force=0 ;;
            0:0) default=CPU; cpu_force=0 ;;
            cpu:0|1:1) ;;
            *) die "unexpected $driver single-row policy (force=$mode)" ;;
        esac
    done
    : > "$rates" || exit 1
    for ((round=1; round<=rounds; round++)); do
        echo "Round $round/$rounds" >> "$log"
        pp=$(bench_sample FreeRKNPU 512 0) || die "invalid NPU prefill; see $log"
        pp_cpu=$(bench_sample CPU 512 0) || die "invalid CPU prefill; see $log"
        tg_host=$(bench_sample FreeRKNPU 0 128 "$cpu_force" cpu) || die "invalid CPU decode; see $log"
        tg_npu=$(bench_sample FreeRKNPU 0 128 "$npu_force") || die "invalid NPU decode; see $log"
        tg_cpu=$(bench_sample CPU 0 128) || die "invalid CPU control; see $log"
        echo "$pp $pp_cpu $tg_host $tg_npu $tg_cpu" >> "$rates" || exit 1
        if [[ $driver == rocket ]]; then
            check_rocket_decode ".ci/llama-bench-FreeRKNPU-0-128-$npu_force.log"
        elif [[ $default != NPU ]]; then
            die "rknpu must default to NPU decode"
        fi
    done
    local table
    table=$(python3 scripts/ci_quality.py throughput "$rates" "$rounds" "$default") || die "invalid paired results"
    printf '%s\n\n%s\n' "$summary" "$table"
    if [[ -n ${REPORT_DIR:-} ]]; then
        echo "decode=$default" >> "$GITHUB_OUTPUT" || exit 1
    elif [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
        printf '%s\n\n%s\n' "$summary" "$table" >> "$GITHUB_STEP_SUMMARY" || exit 1
    fi
    if [[ $driver == rocket ]]; then
        if (( sync_total )); then
            printf '\n| Synchronous batches | Scheduled fallbacks | Wait (µs) |\n|---:|---:|---:|\n| %s | %s | %s |\n' \
                "$sync_total" "$fallback_total" "$(cat /sys/module/rocket/parameters/rocket_wait_us 2>/dev/null || echo unknown)"
        else
            printf '\nRocket decode: scheduled submission (synchronous batches unavailable or disabled).\n'
        fi
    fi | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" || exit 1
    if [[ -z ${REPORT_DIR:-} && -f .ci/llama-cpu-limited ]]; then
        printf '\n**Thermally limited:** CPU rates and speedups are indicative.\n' | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" || exit 1
        rm -f .ci/llama-cpu-limited
    fi
    greedy_parity
}

check_rocket_decode() {
    local decode_log=$1 batches fallbacks
    if grep -q 'FreeRKNPU: rocket_shared_vm=.* sync_batch=1$' "$decode_log"; then
        [ "$default" = NPU ] || die "synchronous Rocket must default to NPU decode"
        read -r batches fallbacks < <(awk -F'[= ]' '
            /^FreeRKNPU: rocket_sync_batches=[0-9]+ fallbacks=[0-9]+$/ { b += $3; f += $5 }
            END { print b+0, f+0 }' "$decode_log")
        [ "$batches" -gt 0 ] || die "no synchronous Rocket batches completed in NPU decode"
        sync_total=$((sync_total + batches))
        fallback_total=$((fallback_total + fallbacks))
    else
        [ "${REQUIRE_ROCKET_SYNC:-0}" != 1 ] || die "patched Rocket qualification requires synchronous NPU decode; see $decode_log"
        [ "$default" = CPU ] || die "unexpected NPU default without synchronous Rocket"
        if [ -e /sys/module/rocket/parameters/rocket_npu_clk_hz ]; then
            echo "::warning::Patched Rocket has synchronous decode disabled or unavailable. Check the loaded module and its rocket_retain_vm and rocket_sync_batch settings."
        fi
    fi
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
cmake -S "$llama_dir" -B "$llama_build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
    -DGGML_FREERKNPU=ON -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF \
    -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$provider" \
    -Dfreerknpu_DIR:PATH="$prefix/lib/cmake/freerknpu" > "$log_base-configure.log" 2>&1 \
    || { tail -20 "$log_base-configure.log"; exit 1; }
targets=(test-backend-ops)
if [ "$build_only" = 0 ] && [ "$ops_only" = 0 ]; then targets+=(llama-completion); fi
if [ "$paired" = 0 ] && [ "$ops_only" = 0 ]; then targets+=(llama-cli llama-bench); fi
cmake --build "$llama_build" --target "${targets[@]}" -j "$jobs" > "$log_base-build.log" 2>&1 \
    || { tail -20 "$log_base-build.log"; exit 1; }
verify_runtime "$llama_build" "$llama_build/bin/test-backend-ops" "$log_base-libs.log"
note "  [ok] built"

if [ "$build_only" = 1 ]; then
    LD_LIBRARY_PATH="$prefix/lib:$llama_build/bin" bash scripts/ci_ggml_ops.sh \
        "$llama_build/bin" "$llama_dir" "$llama_build/test-scalar" --build-only || exit 1
    note "  [ok] build-only complete"
    exit 0
fi

step "test-backend-ops"
backend_log=$log_base-test-backend-ops.log
# Exercise all supported shapes, including single rows normally scheduled on the CPU.
LD_LIBRARY_PATH="$prefix/lib:$llama_build/bin" FREERKNPU_DRIVER="$driver" \
    bash scripts/ci_ggml_ops.sh "$llama_build/bin" "$llama_dir" "$llama_build/test-scalar" > "$backend_log" 2>&1
rc=$?
passes=$(grep -c 'MUL_MAT.*OK' "$backend_log")
if [ "$rc" != 0 ] || [ "$passes" -lt "$expected_mul_mat" ] \
    || ! grep -qE 'Backend FreeRKNPU:.*OK' "$backend_log"; then
    tail -20 "$backend_log"
    die "test-backend-ops failed (exit $rc, $passes MUL_MAT cases passed; expected at least $expected_mul_mat)"
fi
note "  [ok] FreeRKNPU MUL_MAT ($passes cases)"
precision_note=$(grep '^Cancellation M=1 N=1 K=2:' "$backend_log") || die "missing scalar precision diagnostic"
note "$precision_note"
if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
    printf '\n**Adapter [`%.7s`](https://github.com/allbilly/llama.cpp/commit/%s)** · %s\n\n' \
        "$llama_commit" "$llama_commit" "$driver" >> "$GITHUB_STEP_SUMMARY" || exit 1
    if [[ $ops_only == 0 ]]; then
        awk '{gsub(/,/, ""); sub(/\.$/, "", $12);
            print "| FP16 rounding · M=1, N=1, K=2 | NPU | FP16 reference | FP32 reference | FP32 NMSE |"
            print "|:---|---:|---:|---:|---:|"
            print "| Exact FP16 match |", $6, "|", $9, "|", $12, "|", $14, "|"
            print "\nCancellation amplifies FP16 rounding. Only the FP32 comparison (limit " $16 ") is non-blocking.\n"
        }' <<< "$precision_note" >> "$GITHUB_STEP_SUMMARY" || exit 1
    fi
    printf '| Native | Dynamic plugins | MUL_MAT passed | F16 inference |\n|:---|:---|---:|:---|\n' >> "$GITHUB_STEP_SUMMARY" || exit 1
fi
if [[ $ops_only == 1 ]]; then
    printf '| ON | OFF | %s | Skipped (ops only) |\n' "$passes" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" || exit 1
    exit 0
fi

smoke_inference() {
    local build=$1 native=$2 dl=$3 report=$4
    local cache=$build/CMakeCache.txt
    grep -Fxq "GGML_NATIVE:BOOL=$native" "$cache" && grep -Fxq "GGML_BACKEND_DL:BOOL=$dl" "$cache" \
        || die "unexpected configuration in $cache"
    printf '%s %s GGML_NATIVE=%s GGML_BACKEND_DL=%s\n' "$llama_commit" "$driver" "$native" "$dl" > "$report"
    FREERKNPU_PROFILE=1 FREERKNPU_FORCE_MATMUL=0 FREERKNPU_DRIVER="$driver" LD_LIBRARY_PATH="$prefix/lib:$build/bin" \
        "$build/bin/llama-completion" -v -m "$model" -dev FreeRKNPU -ngl 99 -c 512 -t 4 \
        --no-warmup -no-cnv -p "Hello from the board" -n 4 --temp 0 >> "$report" 2>&1 \
        || { tail -20 "$report"; die "inference failed; see $report"; }
    grep -q 'using device FreeRKNPU' "$report" && grep -Eq 'file type += F16' "$report" \
        && grep -Eq 'eval time +.* / +[1-9][0-9]* runs' "$report" \
        && check_profile "$report" "$driver" npu || die "missing F16 inference or submissions in $report"
    printf '| %s | %s | %s | NPU submissions verified |\n' "$native" "$dl" "$passes" \
        | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" || exit 1
}

smoke_inference "$llama_build" ON OFF .ci/llama-native-model.log

test_plugins() {
    local build=$1 native=$2 log=$3
    shift 3
    step "dynamic backend loading (GGML_NATIVE=$native)"
    cmake -S "$llama_dir" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE="$native" -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_FREERKNPU=ON \
        -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$provider" \
        -Dfreerknpu_DIR:PATH="$prefix/lib/cmake/freerknpu" \
        > "$log-configure.log" 2>&1 || { tail -20 "$log-configure.log"; exit 1; }
    cmake --build "$build" --target ggml-freerknpu ggml-cpu test-backend-ops "$@" -j "$jobs" \
        > "$log-build.log" 2>&1 || { tail -20 "$log-build.log"; exit 1; }
    verify_runtime "$build" "$build/bin/libggml-freerknpu.so" "$log-libs.log"
    grep -Fxq "GGML_NATIVE:BOOL=$native" "$build/CMakeCache.txt" || die "unexpected native flag in $build"
    FREERKNPU_DRIVER="$driver" LD_LIBRARY_PATH="$prefix/lib:$build/bin" \
        bash scripts/ci_ggml_ops.sh "$build/bin" "$llama_dir" "$build/test-scalar" > "$log-ops.log" 2>&1 \
        || { tail -20 "$log-ops.log"; exit 1; }
    grep -q 'loaded FreeRKNPU backend' "$log-ops.log" && grep -q 'Backend FreeRKNPU:.*OK' "$log-ops.log" \
        && [ "$(grep -c 'MUL_MAT.*OK' "$log-ops.log")" = "$passes" ] || die "plugin ops mismatch; see $log-ops.log"
}

portable=$PWD/.ci/llama-build-portable
test_plugins "$portable" OFF .ci/llama-portable llama-completion
smoke_inference "$portable" OFF ON .ci/llama-portable-model.log

dl_build=$PWD/.ci/llama-build-dl
model_bin=$llama_build/bin
if [ "$paired" = 1 ]; then
    test_plugins "$dl_build" ON .ci/llama-dl llama-cli llama-bench llama-perplexity
    model_bin=$dl_build/bin
fi

step "model smoke"
model_log=.ci/llama-model.log
GGML_SCHED_DEBUG=2 LD_LIBRARY_PATH="$prefix/lib:$model_bin" FREERKNPU_DRIVER="$driver" \
    "$model_bin/llama-cli" -v -m "$model" -dev FreeRKNPU -ngl 99 \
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

if [ "$paired" = 1 ]; then
    step "paired CPU and FreeRKNPU llama-bench"
    paired_bench
fi
