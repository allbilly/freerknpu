#!/usr/bin/env bash
# Build a clean llama-bench and FreeRKNPU plugin for scripts/bench_pp512.sh.
# Usage: scripts/bench_build_pp512.sh
# Optional: JOBS=4 TMPDIR=/tmp LLAMA_COMMIT=<full SHA> scripts/bench_build_pp512.sh
# Uses this FreeRKNPU checkout and a fresh llama.cpp clone. Verifies the header,
# exported scheduling hint and plugin linkage. Does not pin clocks or time inference.
# Keep the printed directory until both boards have completed their benchmarks.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=${LLAMA_COMMIT:-8634ee19e3207c47a85f7ff8e12990ada3250c9e}
[[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo "Expected a full llama.cpp SHA" >&2; exit 2; }
jobs=${JOBS:-4}
root=$(mktemp -d "${TMPDIR:-/tmp}/pp-build.XXXXXX")
root=$(realpath "$root")
prefix=$root/install
echo "Build directory: $root"
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH CXXFLAGS CPPFLAGS
git init -q "$root/llama"
git -C "$root/llama" fetch --depth=1 https://github.com/allbilly/llama.cpp.git "$revision"
git -C "$root/llama" checkout --detach FETCH_HEAD
[[ $(git -C "$root/llama" rev-parse HEAD) == "$revision" ]]

cmake -S . -B "$root/fbuild" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$root/fbuild" --target install -j "$jobs"
grep -F 'bool freerknpu_prefers_matmul(' "$prefix/include/freerknpu.h"
nm -D "$prefix/lib/libfreerknpu.so" | grep ' T freerknpu_prefers_matmul$'

# An imported CMake target can put the header behind a stale system installation.
cmake -S "$root/llama" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_FREERKNPU=ON \
    -DLLAMA_BUILD_TESTS=ON -DGGML_BUILD_TESTS=OFF \
    -Dfreerknpu_DIR:PATH="$prefix/lib/cmake/freerknpu" -DCMAKE_CXX_FLAGS:STRING="-I$prefix/include"
cmake --build "$root/build" --target ggml-freerknpu ggml-cpu llama-bench test-backend-ops -j "$jobs"
bin=$root/build/bin
linked=$(LD_LIBRARY_PATH="$prefix/lib:$bin" ldd "$bin/libggml-freerknpu.so" |
    awk '$1 ~ /^libfreerknpu\.so/ {print $3}')
[[ -n $linked && $linked -ef $prefix/lib/libfreerknpu.so ]] || {
    echo "Unexpected FreeRKNPU library: $linked" >&2
    exit 1
}
echo "Verified FreeRKNPU: $linked"
printf 'export BENCH_BIN=%q\n' "$bin"
