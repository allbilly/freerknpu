#!/usr/bin/env bash
# Run once per board. Keep GPU libraries out of CPU/NPU discovery.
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
work=$(mktemp -d "$PWD/.ci/vulkan.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
unset VK_DRIVER_FILES VK_ICD_FILENAMES VK_ADD_DRIVER_FILES
vulkan_args=()
case ${1:-} in
rocket)
    mesa=26.2.4-1ubuntu1~26.04.1
    driver="PanVK $mesa"
    pp_ub=8
    device='Vulkan0: Mali-G610 MC4'
    identity='Mali-G610 MC4 (panvk)'
    export VK_DRIVER_FILES="$work/usr/share/vulkan/icd.d/panfrost_icd.json"
    ;;
rknpu)
    driver='Arm g29p1-11eac1, revision 21'
    pp_ub=512
    device='Vulkan0: Mali-G610 ('
    identity='arm_release_ver: g29p1-11eac1, rk_so_ver: 21'
    export VK_ICD_FILENAMES="$work/mali.json"
    vulkan_args=(-DVulkan_INCLUDE_DIR="$work/Vulkan-Headers-1.4.328/include"
                 -DVulkan_LIBRARY="$work/usr/lib/aarch64-linux-gnu/libvulkan.so.1")
    ;;
*) echo "Usage: $0 rocket|rknpu" >&2; exit 2 ;;
esac
(
    cd "$work"
    if [[ $1 == rocket ]]; then
        apt-get download "mesa-vulkan-drivers=$mesa" glslc=2026.1-1 libshaderc1=2026.1-1
    else
        apt-get download libvulkan1=1.3.204.1-2
        curl -fsSL --retry 3 -o headers.tar.gz \
            https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/v1.4.328
        curl -fsSL --retry 3 -o libmali.so \
            https://raw.githubusercontent.com/JeffyCN/mirrors/4d1814ebc46ddbc3345a985743cc52eb4e5f885d/lib/aarch64-linux-gnu/libmali-valhall-g610-g29p1.so
        sha256sum -c - <<'SUMS'
3ad56d387179b47dd632432ccf989bbb69773e1d732692b7bbad9c4d36aa1304  headers.tar.gz
3501ba550f3e6f1fda8d2a703f3820259bf433c900b085844ac625fb1e3f7aa6  libmali.so
SUMS
        tar xzf headers.tar.gz
        printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s/libmali.so","api_version":"1.4.305"}}\n' "$work" > mali.json
    fi
    for pkg in *.deb; do dpkg-deb -x "$pkg" .; done
) 2>&1 | tee "$log-packages.log"
export PATH="$work/usr/bin:$PATH"
export LD_LIBRARY_PATH="$work/usr/lib/aarch64-linux-gnu:$dl/bin"
export VK_DRIVER_FILES="$work/usr/share/vulkan/icd.d/panfrost_icd.json"
export XDG_CACHE_HOME="$work/cache"
cmake -S "$src" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON \
    -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON -DGGML_FREERKNPU=OFF \
    -DLLAMA_BUILD_SERVER=OFF "${vulkan_args[@]}" 2>&1 | tee "$log-configure.log"
cmake --build "$work/build" --target ggml-vulkan -j4 2>&1 | tee "$log-build.log"
bin=$work/build/bin
cp "$dl/cpu-only/"{llama-bench,libggml-cpu.so} "$bin/"
"$bin/llama-bench" --list-devices 2>&1 | tee "$log-devices.log"
grep -F "$device" "$log-devices.log"
grep -F "$identity" "$log-devices.log"

sample() {
    local p=$1 n=$2 ub=$3 out=$log-$1
    timeout 300 taskset -c 4-7 "$bin/llama-bench" -m "$model" -dev Vulkan0 -ngl 99 \
        -p "$p" -n "$n" -ub "$ub" -t 4 -fa 1 -r 1 -v -o json \
        > "$out-json.log" 2> "$out.log" || { tail -20 "$out.log" >&2; return 1; }
    grep -q 'offloaded 31/31 layers to GPU' "$out.log" || return 1
    grep -q 'Vulkan0 model buffer size' "$out.log" || return 1
    grep -Eq 'flash_attn += enabled' "$out.log" || return 1
    python3 - "$out-json.log" "$p" "$n" "$ub" "$identity" <<'PY'
import json, math, sys
with open(sys.argv[1]) as f:
    # The Arm ICD prints its banner both before and inside the JSON array.
    row, = json.loads("".join(line for line in f if line.rstrip() != sys.argv[5]))
if [row[k] for k in ("n_prompt", "n_gen", "n_ubatch")] != list(map(int, sys.argv[2:5])):
    sys.exit("Unexpected Vulkan benchmark shape")
rate = row["avg_ts"]
if not math.isfinite(rate) or rate <= 0 or not row["flash_attn"] or row["devices"] != "Vulkan0":
    sys.exit("Invalid Vulkan measurement")
print(f"{rate:.2f}")
PY
}
# A cold Shaderc build can leave the board thermally capped.
deadline=$((SECONDS + 120))
until scripts/clock_check.sh > "$log-clocks.log" 2>&1; do
    if (( SECONDS >= deadline )); then
        cat "$log-clocks.log" >&2
        exit 1
    fi
    sleep 5
done
pp=$(sample 512 0 "$pp_ub")
tg=$(sample 0 128 512)
scripts/clock_check.sh 2>&1 | tee -a "$log-clocks.log"
tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" <<EOF

### SmolLM2-135M-Instruct-F16 · Mali-G610 MC4 ($driver)

| Backend | pp512 (tokens/s) | tg128 (tokens/s) |
|:---|---:|---:|
| Vulkan | $pp | $tg |

FA on, 31/31 layers offloaded, one warmed sample each. Requested microbatch:
pp512 \`-ub $pp_ub\`, tg128 \`-ub 512\`. Rates are indicative.
EOF
