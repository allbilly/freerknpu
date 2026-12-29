#!/usr/bin/env bash
# Transcribe the bundled JFK sample with whisper.cpp parakeet-cli and the
# smallest Parakeet model (TDT 0.6B), using the FreeRKNPU ggml backend plugin
# built by scripts/ci_llamacpp.sh. F16 weights offload MUL_MAT to the NPU;
# the CPU run (-ng) must produce the identical transcript.
#
# Usage: scripts/ci_parakeet.sh [--driver rknpu|rocket] [--model PATH]
#                              [--whisper-dir PATH] [--plugin PATH]
#   --driver       driver for the NPU run (default rknpu)
#   --model       F16 Parakeet GGUF (default $HOME/.cache/freerknpu/models/...)
#   --whisper-dir existing whisper.cpp checkout at the pinned commit
#   --plugin      libggml-freerknpu.so (default .ci/llama-build-dl/bin/...)
#
# Run after scripts/ci_llamacpp.sh --paired, which builds the dynamic
# FreeRKNPU plugin. Exit codes: 0 passed, 1 failed, 2 usage, 77 driver
# unavailable (profile check found no submissions).
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
source scripts/board_lock.sh
source scripts/ci_profile.sh || exit 1
source scripts/ci_toolchain.sh

driver=rknpu
model=$HOME/.cache/freerknpu/models/ggml-parakeet-tdt-0.6b-v3-f16.bin
model_sha=833bffc9513b2cae867ee9e51633cfd11e4d51aaa5597c8ac02159385a2b426f
model_url=https://huggingface.co/ggml-org/parakeet-GGUF/resolve/35156454d1a39de06863303dd209fd2bed6ee079/ggml-parakeet-tdt-0.6b-v3-f16.bin
whisper_dir=
plugin=.ci/llama-build-dl/bin/libggml-freerknpu.so
whisper_commit=c331e9ca30b539cb5104150cabd654b6d6cd011c
whisper_repo=https://github.com/ggml-org/whisper.cpp
prefix=.ci/build/install

note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { printf '\n[parakeet] %s\n' "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        --driver) driver=${2:?}; shift 2 ;;
        --model) model=${2:?}; shift 2 ;;
        --whisper-dir) whisper_dir=${2:?}; shift 2 ;;
        --plugin) plugin=${2:?}; shift 2 ;;
        *) die "unknown option: $1" ;;
    esac
done

case $driver in
    rknpu|rocket) ;;
    *) die "driver must be rknpu or rocket" ;;
esac

if ! echo "$model_sha  $model" | sha256sum --check --status 2>/dev/null; then
    step "download Parakeet TDT 0.6B v3 F16"
    mkdir -p "$(dirname "$model")" || exit 1
    curl -fL --retry 3 --retry-delay 2 -o "$model.part" "$model_url" \
        || die "cannot download Parakeet model"
    echo "$model_sha  $model.part" | sha256sum -c - || die "Parakeet model hash mismatch"
    mv "$model.part" "$model"
fi

if [ -n "$whisper_dir" ]; then
    [ -e "$whisper_dir/.git" ] || die "missing whisper.cpp checkout: $whisper_dir"
    whisper_dir=$(cd "$whisper_dir" && pwd) || die "cannot resolve $whisper_dir"
    [ "$(git -C "$whisper_dir" rev-parse HEAD)" = "$whisper_commit" ] \
        || die "$whisper_dir is not at pinned whisper.cpp $whisper_commit"
else
    whisper_dir=$PWD/.ci/whisper-src
    if [ ! -d "$whisper_dir/.git" ]; then
        mkdir -p "$whisper_dir" || exit 1
        git -C "$whisper_dir" init -q || exit 1
        git -C "$whisper_dir" remote add origin "$whisper_repo" || exit 1
    fi
    if ! git -C "$whisper_dir" fetch -q --depth 1 origin "$whisper_commit"; then
        git -C "$whisper_dir" fetch -q --depth 1 origin master \
            || die "cannot fetch $whisper_repo at $whisper_commit"
    fi
    git -C "$whisper_dir" checkout -q --detach "$whisper_commit" \
        || die "cannot check out whisper.cpp $whisper_commit"
fi
[ -f "$whisper_dir/samples/jfk.wav" ] || die "missing bundled sample: $whisper_dir/samples/jfk.wav"

[ -f "$plugin" ] || die "missing FreeRKNPU plugin: $plugin (run scripts/ci_llamacpp.sh --paired first)"
plugin_dir=$(dirname "$plugin")

step "build whisper.cpp parakeet-cli"
build=$PWD/.ci/whisper-build
cmake -S "$whisper_dir" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
    > .ci/parakeet-configure.log 2>&1 || { tail -20 .ci/parakeet-configure.log; exit 1; }
cmake --build "$build" --target parakeet-cli -j "$(nproc)" \
    > .ci/parakeet-build.log 2>&1 || { tail -20 .ci/parakeet-build.log; exit 1; }
note "  [ok] parakeet-cli built (whisper.cpp $whisper_commit)"

run_cli() { # cpu|npu, output file
    local mode=$1 out=$2
    if [ "$mode" = cpu ]; then
        GGML_BACKEND_PATH= LD_LIBRARY_PATH="$prefix/lib:$plugin_dir:$build/bin" \
            taskset -c 4-7 "$build/bin/parakeet-cli" \
            -m "$model" -f "$whisper_dir/samples/jfk.wav" -t 4 -ng \
            > "$out" 2> ".ci/parakeet-$mode.log" \
            || { tail -20 ".ci/parakeet-$mode.log"; die "$mode parakeet-cli failed"; }
    else
        GGML_BACKEND_PATH="$plugin" FREERKNPU_PROFILE=1 FREERKNPU_DRIVER="$driver" \
            LD_LIBRARY_PATH="$prefix/lib:$plugin_dir:$build/bin" \
            taskset -c 4-7 "$build/bin/parakeet-cli" \
            -m "$model" -f "$whisper_dir/samples/jfk.wav" -t 4 \
            > "$out" 2> ".ci/parakeet-$mode.log" \
            || { tail -20 ".ci/parakeet-$mode.log"; die "$mode parakeet-cli failed"; }
    fi
}

step "CPU transcription control"
run_cli cpu .ci/parakeet-cpu.txt

step "FreeRKNPU transcription ($driver)"
run_cli npu .ci/parakeet-npu.txt

grep -q 'loaded FreeRKNPU backend' ".ci/parakeet-npu.log" \
    || { tail -20 ".ci/parakeet-npu.log"; die "FreeRKNPU backend not loaded"; }
check_profile ".ci/parakeet-npu.log" "$driver" npu \
    || { tail -20 ".ci/parakeet-npu.log"; die "no NPU submissions in Parakeet run"; }
cmp -s .ci/parakeet-cpu.txt .ci/parakeet-npu.txt \
    || { diff .ci/parakeet-cpu.txt .ci/parakeet-npu.txt; die "CPU and NPU transcripts differ"; }
grep -Fq 'And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.' \
    .ci/parakeet-npu.txt || die "unexpected JFK transcript"

total_time() { # log file
    grep -o 'total time = *[0-9.]*' "$1" | awk '{print $NF}'
}
cpu_ms=$(total_time .ci/parakeet-cpu.log)
npu_ms=$(total_time .ci/parakeet-npu.log)
profile_line=$(grep -m1 '^FreeRKNPU: driver=' .ci/parakeet-npu.log)
[[ $cpu_ms =~ ^[0-9.]+$ && $npu_ms =~ ^[0-9.]+$ ]] \
    || die "missing total time in Parakeet logs"
words=$(wc -w < .ci/parakeet-npu.txt)
speedup=$(awk -v c="$cpu_ms" -v n="$npu_ms" 'BEGIN { printf "%.2f", c / n }')
npu_wps=$(awk -v w="$words" -v n="$npu_ms" 'BEGIN { printf "%.2f", w * 1000 / n }')

if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
        printf '\n### Parakeet TDT 0.6B v3 F16 (whisper.cpp parakeet-cli, %s)\n\n' "$driver"
        printf '| | Total time | Words/s |\n|---|---:|---:|\n'
        printf '| CPU | %s ms | %s |\n' "$cpu_ms" "-"
        printf '| FreeRKNPU | %s ms | %s |\n' "$npu_ms" "$npu_wps"
        printf '\nSpeedup: %sx · %s · Transcript matches CPU control.\n' \
            "$speedup" "$profile_line"
    } >> "$GITHUB_STEP_SUMMARY"
fi
note "  [ok] Parakeet transcription identical on CPU and FreeRKNPU ($driver)"
