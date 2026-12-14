#!/usr/bin/env bash
# Build a pinned allbilly/llama.cpp fork against the current FreeRKNPU install
# and run the downstream FreeRKNPU smoke tests.
#
# Usage: scripts/ci_llamacpp.sh [--driver rknpu|rocket] [--model PATH] [--llama-dir PATH] [--build-only] [--skip-build]
#   --driver rknpu|rocket  driver for test-backend-ops and the model run
#   --model PATH           F16 GGUF for the inference smoke (required unless --build-only)
#   --llama-dir PATH       existing llama.cpp checkout at the pinned commit
#   --build-only           compile the fork and test-backend-ops; run no hardware test
#   --skip-build           use the existing FreeRKNPU install; skip its build and tests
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
llama_commit=6acb841bcb22cbacb5b5b4eecca30c427c9c2780
expected_mul_mat=9
llama_build=$PWD/.ci/llama-build
prefix=$PWD/.ci/build/install

driver=rknpu
model=
llama_dir=
build_only=0
skip_build=0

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
        *) die "expected --driver, --model, --llama-dir, --build-only or --skip-build" ;;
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

mkdir -p .ci || exit 1
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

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
if [ -f "$llama_build/CMakeCache.txt" ] && \
    ! grep -qF "CMAKE_HOME_DIRECTORY:INTERNAL=$llama_dir" "$llama_build/CMakeCache.txt"; then
    # Switching between --llama-dir and the default clone invalidates the cache.
    rm -rf "$llama_build"
fi
cmake -S "$llama_dir" -B "$llama_build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREERKNPU=ON -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF \
    -DCMAKE_PREFIX_PATH="$prefix" > .ci/llama-configure.log 2>&1 \
    || { tail -20 .ci/llama-configure.log; exit 1; }
cmake --build "$llama_build" --target test-backend-ops llama-cli -j "$jobs" > .ci/llama-build.log 2>&1 \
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

step "throughput"
perf=$(grep -E 'print_timing:.*(prompt eval time|\| +eval time)' "$model_log" \
    | sed -E 's/^.*\| +//')
if ! printf '%s\n' "$perf" | grep -q '^prompt eval time' \
    || ! printf '%s\n' "$perf" | grep -q '^eval time'; then
    die "no throughput report in $model_log"
fi
printf '%s\n' "$perf" | while IFS= read -r line; do note "  $line"; done
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
        printf '### %s (%s)\n\n```text\n' "$(basename "$model")" "$driver"
        printf '%s\n' "$perf"
        printf '```\n'
    } >> "$GITHUB_STEP_SUMMARY"
fi
note "  [ok] llama.cpp integration complete"
