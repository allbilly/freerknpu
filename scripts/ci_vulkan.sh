#!/usr/bin/env bash
# Run once per hardware workflow. Keep GPU libraries out of CPU/NPU discovery.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/board_lock.sh
ulimit -c 0
src=$PWD/.ci/llama.cpp
dl=$PWD/.ci/llama-build-dl
model=$HOME/.cache/freerknpu/models/SmolLM2-135M-Instruct-F16.gguf
log=$PWD/.ci/llama-vulkan
[[ $(git -C "$src" rev-parse HEAD) == "${LLAMA_COMMIT:?}" ]]
[[ $(cat .ci/llama-revision.log) == "$LLAMA_COMMIT" ]]
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mesa=26.2.4-1ubuntu1~26.04.1
(
    cd "$work"
    apt-get download "mesa-vulkan-drivers=$mesa" glslc=2026.1-1 libshaderc1=2026.1-1
    for pkg in *.deb; do dpkg-deb -x "$pkg" .; done
) 2>&1 | tee "$log-packages.log"
export PATH="$work/usr/bin:$PATH"
export LD_LIBRARY_PATH="$work/usr/lib/aarch64-linux-gnu:$dl/bin"
export VK_DRIVER_FILES="$work/usr/share/vulkan/icd.d/panfrost_icd.json"
export XDG_CACHE_HOME="$work/cache"
cmake -S "$src" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON \
    -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON -DGGML_FREERKNPU=OFF \
    -DLLAMA_BUILD_SERVER=OFF 2>&1 | tee "$log-configure.log"
cmake --build "$work/build" --target ggml-vulkan -j4 2>&1 | tee "$log-build.log"
bin=$work/build/bin
cp "$dl/cpu-only/"{llama-bench,libggml-cpu.so} "$bin/"
"$bin/llama-bench" --list-devices 2>&1 | tee "$log-devices.log"
grep -Eq 'Vulkan0: Mali-G610 MC4' "$log-devices.log"
grep -F 'Mali-G610 MC4 (panvk)' "$log-devices.log"

sample() {
    local p=$1 n=$2 ub=$3 out=$log-$1
    timeout 300 taskset -c 4-7 "$bin/llama-bench" -m "$model" -dev Vulkan0 -ngl 99 \
        -p "$p" -n "$n" -ub "$ub" -t 4 -fa 1 -r 1 -v -o json \
        > "$out-json.log" 2> "$out.log" || { tail -20 "$out.log" >&2; return 1; }
    grep -q 'offloaded 31/31 layers to GPU' "$out.log" || return 1
    grep -q 'Vulkan0 model buffer size' "$out.log" || return 1
    python3 - "$out-json.log" "$p" "$n" "$ub" <<'PY'
import json, math, sys
with open(sys.argv[1]) as f:
    row, = json.load(f)
if [row[k] for k in ("n_prompt", "n_gen", "n_ubatch")] != list(map(int, sys.argv[2:])):
    sys.exit("Unexpected Vulkan benchmark shape")
rate = row["avg_ts"]
if not math.isfinite(rate) or rate <= 0 or not row["flash_attn"] or row["devices"] != "Vulkan0":
    sys.exit("Invalid Vulkan measurement")
print(f"{rate:.2f}")
PY
}
pp=$(sample 512 0 8)
tg=$(sample 0 128 512)
tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" <<EOF

### SmolLM2-135M-Instruct-F16 · Mali-G610 MC4 (PanVK $mesa)

| Backend | pp512 (tokens/s) | tg128 (tokens/s) |
|:---|---:|---:|
| Vulkan | $pp | $tg |

FA on, 31/31 layers offloaded, one warmed sample each. pp512 uses \`-ub 8\` to avoid
PanVK allocation failures; tg128 uses \`-ub 512\`. GPU clock unpinned; rates are indicative.
EOF
