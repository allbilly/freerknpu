#!/usr/bin/env bash
# Replay SmolLM2-135M's 211 single-row projections with distinct prepared weights.
# Measures synchronous matmul time only, not end-to-end llama.cpp throughput.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
    rocket|rknpu) driver=$1 ;;
    *) echo "usage: $0 rocket|rknpu" >&2; exit 2 ;;
esac
source scripts/board_lock.sh
dir=.ci/decode
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DFREERKNPU_OPENMP=ON
cmake --build "$dir" --target freerknpu -j4
"${CXX:-c++}" -O3 -std=c++17 -Iinclude examples/decode.cpp -L"$dir" \
    -Wl,-rpath,"$PWD/$dir" -lfreerknpu -o "$dir/decode"
git rev-parse HEAD
uname -r
sha256sum "$dir/libfreerknpu.so"
scripts/clock_check.sh
FREERKNPU_PROFILE=1 taskset -c 4-7 "$dir/decode" "$driver"
scripts/clock_check.sh
