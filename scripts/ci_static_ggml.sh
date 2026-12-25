#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/board_lock.sh
runtime="$PWD/.ci/build/install"
prefix="$PWD/.ci/static-install"
cmake -S "${1:-.ci/llama.cpp}" -B .ci/ggml-export -DBUILD_SHARED_LIBS=OFF \
    -DGGML_FREERKNPU=ON -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$PWD/cmake/test-legacy-adapter.cmake" \
    -Dfreerknpu_DIR="$runtime/lib/cmake/freerknpu" \
    -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build .ci/ggml-export --target ggml -j3
cmake --install .ci/ggml-export/ggml
cmake -S tests/ggml-consumer -B .ci/ggml-consumer \
    -Dggml_DIR="$prefix/lib/cmake/ggml" -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="$PWD/cmake/test-legacy-adapter.cmake" \
    -Dfreerknpu_DIR="$runtime/lib/cmake/freerknpu"
cmake --build .ci/ggml-consumer
LD_LIBRARY_PATH="$runtime/lib" .ci/ggml-consumer/consumer
