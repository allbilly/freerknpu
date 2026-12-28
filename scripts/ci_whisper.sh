#!/usr/bin/env bash
# Test the published llama.cpp PR plugin with stock whisper.cpp.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/board_lock.sh
driver=${1:?expected rocket or rknpu}
[[ $driver == rocket || $driver == rknpu ]]
repo=https://github.com/ggml-org/whisper.cpp.git
whisper=${WHISPER_COMMIT:-master}
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
    [[ $whisper =~ ^[0-9a-f]{40}$ ]] || { echo "Missing or invalid candidate Whisper SHA" >&2; exit 1; }
fi
adapter=e1970a9b19026d492eccbe6c8d95d17fd7a1d717
prefix=$PWD/.ci/build/install
log=$PWD/.ci/whisper
work=$(mktemp -d "$PWD/.ci/whisper.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cache=$HOME/.cache/freerknpu/whisper
mkdir -p "$cache" "$work/whisper" "$work/adapter"

fetch() {
    local file=$cache/$1
    if [[ ! -f $file ]] || ! echo "$2  $file" | sha256sum -c --status; then
        curl -fsSL --retry 3 "$3" -o "$file.part"
        echo "$2  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
}
git init -q "$work/whisper"
git -C "$work/whisper" fetch -q --no-tags --depth=1 "$repo" "$whisper"
git -C "$work/whisper" checkout -q --detach FETCH_HEAD
head=$(git -C "$work/whisper" rev-parse HEAD)
[[ $whisper == master || $head == "$whisper" ]]
whisper=$head
echo "Testing whisper.cpp $whisper"
fetch "$adapter.tar.gz" 1350eb17e507f484221b5df49b8442ceb103238279985f2fb44ca963a2129f67 \
    "https://codeload.github.com/allbilly/llama.cpp/tar.gz/$adapter"
fetch ggml-base.en.bin a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002 \
    https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en.bin
tar -xzf "$cache/$adapter.tar.gz" --strip-components=1 -C "$work/adapter"
common=(-DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON)
{
    cmake -S "$work/adapter" -B "$work/plugin" "${common[@]}" -DGGML_FREERKNPU=ON \
        -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$PWD/cmake/test-legacy-adapter.cmake" \
        -Dfreerknpu_DIR:PATH="$prefix/lib/cmake/freerknpu" -DLLAMA_BUILD_SERVER=OFF
    cmake --build "$work/plugin" --target ggml-freerknpu -j4
    cmake -S "$work/whisper" -B "$work/build" "${common[@]}" -DWHISPER_BUILD_SERVER=OFF
    cmake --build "$work/build" --target whisper-cli ggml-cpu -j4
} > "$log-build.log" 2>&1

unset GGML_BACKEND_PATH LD_PRELOAD
export LD_LIBRARY_PATH="$prefix/lib:$work/build/bin"
plugin=$work/plugin/bin/libggml-freerknpu.so
ldd "$plugin" > "$log-libs.log"
linked=$(awk '$1 ~ /^libfreerknpu\.so/ {print $3}' "$log-libs.log")
[[ $linked -ef $prefix/lib/libfreerknpu.so ]]
export FREERKNPU_PROFILE=1 FREERKNPU_DRIVER="$driver"
for mode in cpu npu; do
    if [[ $mode == npu ]]; then export GGML_BACKEND_PATH="$plugin"; fi
    timeout 120 taskset -c 4-7 "$work/build/bin/whisper-cli" -t 4 \
        -m "$cache/ggml-base.en.bin" -f "$work/whisper/samples/jfk.wav" \
        -otxt -of "$work/$mode" > "$log-$mode.log" 2>&1
    cp "$work/$mode.txt" "$log-$mode-text.log"
done
if grep -q FreeRKNPU "$log-cpu.log"; then echo "CPU control loaded FreeRKNPU"; exit 1; fi
grep -F "loaded FreeRKNPU backend from $plugin" "$log-npu.log"
grep -E "FreeRKNPU: driver=$driver matmuls=[1-9][0-9]* submissions=[1-9][0-9]*$" "$log-npu.log"
python3 - "$log" "$whisper" "$adapter" <<'PY' | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
import pathlib, re, sys

log, whisper, adapter = sys.argv[1:]
expected = "and so my fellow americans ask not what your country can do for you ask what you can do for your country"
rows = []
for mode in ("cpu", "npu"):
    text = pathlib.Path(f"{log}-{mode}-text.log").read_text()
    if " ".join(re.findall(r"\w+", text.lower())) != expected:
        sys.exit(f"Unexpected {mode} transcript: {text}")
    output = pathlib.Path(f"{log}-{mode}.log").read_text()
    times = []
    for stage in ("encode", "total"):
        match = re.search(rf"whisper_print_timings:\s+{stage} time =\s+(\d+\.\d+) ms", output)
        if not match or float(match[1]) <= 0:
            sys.exit(f"Invalid {mode} {stage} time")
        times.append(match[1])
    rows.append(times)
print("\n### Whisper base.en · jfk.wav (11 s)\n")
print(f"whisper.cpp `{whisper}` · llama.cpp plugin `{adapter}`\n")
print("| Backend | Encode (ms) | Total (ms) |")
print("|:---|---:|---:|")
for name, (encode, total) in zip(("CPU", "CPU + FreeRKNPU"), rows):
    print(f"| {name} | {encode} | {total} |")
print("\nBoth transcripts match the reference words. NPU submissions verified.")
print("One run each, four threads on cores 4–7. Timings are indicative.\n")
PY
