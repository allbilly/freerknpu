#!/usr/bin/env bash
# Build, test, install and validate FreeRKNPU.
#
# Usage: scripts/ci_build.sh
#
# The build directory is .ci/build. Configure it first with CMake to select
# BUILD_SHARED_LIBS, FREERKNPU_OPENMP, the build type or another compiler;
# this script keeps the cached values. Without a cache the CMake defaults
# apply.
#
# Exit codes: 0 passed, 1 failed.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
source scripts/board_lock.sh

[ $# -eq 0 ] || { printf '[!] ci_build.sh takes no arguments\n' >&2; exit 2; }

dir=$(realpath -m .ci/build) || exit 1
prefix=$dir/install
consumer=$dir/consumer
consumer_c=$dir/consumer-c
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}

step_n=0
note() { printf '%s\n' "$*"; }
step() { step_n=$((step_n + 1)); printf '\n[build %d/4] %s\n' "$step_n" "$*"; }

mkdir -p "$dir" || exit 1
build_type=$(sed -n 's/^CMAKE_BUILD_TYPE:[^=]*=//p' "$dir/CMakeCache.txt" 2>/dev/null)
[ -n "$build_type" ] || build_type=Release

step "configure"
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE="$build_type" \
    -DBUILD_TESTING=ON \
    -DFREERKNPU_BUILD_EXAMPLES=ON \
    -DFREERKNPU_WERROR=ON \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    > "$dir/configure.log" 2>&1 || { tail -20 "$dir/configure.log"; exit 1; }

step "build"
cmake --build "$dir" -j"$jobs" > "$dir/build.log" 2>&1 \
    || { tail -20 "$dir/build.log"; exit 1; }

step "test"
(cd "$dir" && ctest --no-tests=error --output-on-failure --timeout 300 2>&1 | tee "$dir/test.log") || exit 1

step "install and consumer"
rm -rf -- "$prefix" "$consumer" "$consumer_c" || exit 1
cmake --install "$dir" --prefix "$prefix" > "$dir/install.log" 2>&1 || { tail -20 "$dir/install.log"; exit 1; }
if [ -f "$dir/install_manifest.txt" ]; then
    grep -E '\.(so|a)$' "$dir/install_manifest.txt" | sed 's/^/  library: /'
fi
cc=$(sed -n 's/^CMAKE_C_COMPILER:[^=]*=//p' "$dir/CMakeCache.txt")
c_flags=$(sed -n 's/^CMAKE_C_FLAGS:[^=]*=//p' "$dir/CMakeCache.txt")
cxx=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$dir/CMakeCache.txt")
cxx_flags=$(sed -n 's/^CMAKE_CXX_FLAGS:[^=]*=//p' "$dir/CMakeCache.txt")
exe_flags=$(sed -n 's/^CMAKE_EXE_LINKER_FLAGS:[^=]*=//p' "$dir/CMakeCache.txt")
consumer_args=()
[ -n "$cxx" ] && consumer_args+=(-DCMAKE_CXX_COMPILER="$cxx")
[ -n "$cxx_flags" ] && consumer_args+=(-DCMAKE_CXX_FLAGS="$cxx_flags")
[ -n "$exe_flags" ] && consumer_args+=(-DCMAKE_EXE_LINKER_FLAGS="$exe_flags")
consumer_c_args=("${consumer_args[@]}")
[ -n "$cc" ] && consumer_c_args+=(-DCMAKE_C_COMPILER="$cc")
[ -n "$c_flags" ] && consumer_c_args+=(-DCMAKE_C_FLAGS="$c_flags")
cmake -S tests/consumer -B "$consumer" \
    -Dfreerknpu_DIR="$prefix/lib/cmake/freerknpu" \
    "${consumer_args[@]}" > "$dir/consumer.log" 2>&1 || { tail -20 "$dir/consumer.log"; exit 1; }
cmake --build "$consumer" -j"$jobs" >> "$dir/consumer.log" 2>&1 \
    || { tail -20 "$dir/consumer.log"; exit 1; }
LD_LIBRARY_PATH="$prefix/lib" "$consumer/consumer" || exit 1
note "  [ok] consumer"
# A C-only project must be able to consume the installed package, including
# the static library, through the same generated CMake config.
cmake -S tests/consumer-c -B "$consumer_c" \
    -Dfreerknpu_DIR="$prefix/lib/cmake/freerknpu" \
    "${consumer_c_args[@]}" > "$dir/consumer-c.log" 2>&1 \
    || { tail -20 "$dir/consumer-c.log"; exit 1; }
cmake --build "$consumer_c" -j"$jobs" >> "$dir/consumer-c.log" 2>&1 \
    || { tail -20 "$dir/consumer-c.log"; exit 1; }
LD_LIBRARY_PATH="$prefix/lib" "$consumer_c/consumer-c" || exit 1
note "  [ok] C consumer"
