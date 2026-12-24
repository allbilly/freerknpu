#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/board_lock.sh
source scripts/ci_profile.sh
export FREERKNPU_DRIVER=${1:?driver required}
model=${2:?model required}
bin=$PWD/.ci/llama-build-dl/bin
chunks=${3:-4}
[[ $chunks == 4 || $chunks == 100 ]] || { echo "Expected 4 or 100 chunks" >&2; exit 2; }
corpus=.ci/wiki.test.raw
if [[ ! -f $corpus ]]; then
    archive=.ci/wikitext-2-raw-v1.zip
    curl -fsSL --retry 3 https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip -o "$archive"
    echo "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11  $archive" | sha256sum -c -
    unzip -p "$archive" wikitext-2-raw/wiki.test.raw > "$corpus.part"
    mv "$corpus.part" "$corpus"
fi
echo "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08  $corpus" | sha256sum -c -
cp "$bin/llama-perplexity" "$bin/../cpu-only/"
for device in none FreeRKNPU; do
    exe=$bin/llama-perplexity
    layers=99
    if [[ $device == none ]]; then
        exe=$bin/../cpu-only/llama-perplexity
        layers=0
    fi
    log=.ci/llama-ppl-wikitext2-$chunks-$device.log
    cmd=(taskset -c 4-7 "$exe" -v -m "$model" -f "$corpus" -c 512 -b 512 --chunks "$chunks"
         -t 4 -fa on -dev "$device" -ngl "$layers")
    {
        git rev-parse HEAD
        cat .ci/llama-revision.log
        sha256sum "$model" "$corpus"
        echo "$FREERKNPU_DRIVER ${cmd[*]}"
    } > "$log"
    FREERKNPU_PROFILE=1 FREERKNPU_FORCE_MATMUL=0 LD_LIBRARY_PATH="$PWD/.ci/build/install/lib:$bin" "${cmd[@]}" >> "$log" 2>&1 || {
        tail -30 "$log"
        exit 1
    }
    grep -q "over $chunks chunks" "$log"
    if [[ $device == FreeRKNPU ]]; then
        grep -q 'using device FreeRKNPU' "$log"
        check_profile "$log" "$FREERKNPU_DRIVER" npu || { echo "Missing NPU submissions in $log" >&2; exit 1; }
    elif grep -qE 'using device FreeRKNPU|FreeRKNPU: driver=' "$log"; then
        echo "Unexpected FreeRKNPU device in CPU perplexity control" >&2
        exit 1
    fi
done
python3 scripts/ci_quality.py ppl "$FREERKNPU_DRIVER" "$chunks" \
    ".ci/llama-ppl-wikitext2-$chunks-none.log" ".ci/llama-ppl-wikitext2-$chunks-FreeRKNPU.log" \
    | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
