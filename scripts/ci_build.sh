#!/usr/bin/env bash
# Build and validate FreeRKNPU.
#
# Usage: scripts/ci_build.sh [options]
#   --dir DIR          build directory (default .ci/build)
#   --compiler CXX     C++ compiler (default CXX or g++)
#   --shared ON|OFF    BUILD_SHARED_LIBS (default ON)
#   --openmp ON|OFF    FREERKNPU_OPENMP (default ON)
#   --tests REGEX      ctest selection (default .)
#   --jobs N           parallel jobs (default FREERKNPU_JOBS or 2)
#
# Exit codes: 0 passed, 1 failed.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

dir=.ci/build
compiler=${CXX:-g++}
shared=ON
openmp=ON
tests=.
jobs=${FREERKNPU_JOBS:-2}

step_n=0
note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }
step() { step_n=$((step_n + 1)); printf '\n[build %d/4] %s\n' "$step_n" "$*"; }

while [ $# -gt 0 ]; do
    case $1 in
        --dir) dir=${2:?}; shift 2 ;;
        --compiler) compiler=${2:?}; shift 2 ;;
        --shared) shared=${2:?}; shift 2 ;;
        --openmp) openmp=${2:?}; shift 2 ;;
        --tests) tests=${2:?}; shift 2 ;;
        --jobs) jobs=${2:?}; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ $shared =~ ^(ON|OFF)$ ]] || die "shared must be ON or OFF"
[[ $openmp =~ ^(ON|OFF)$ ]] || die "openmp must be ON or OFF"
[ -n "$tests" ] || die "tests must not be empty"
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die "jobs must be a positive integer"

dir=$(realpath -m "$dir") || exit 1
prefix=$dir/install
consumer=$dir/consumer
mkdir -p "$dir" || exit 1
printf 'compiler=%s\nshared=%s\nopenmp=%s\n' "$compiler" "$shared" "$openmp" > "$dir/build-info" || exit 1
# Switching compilers in an existing CMake cache can discard the requested build options.
rm -f "$dir/CMakeCache.txt" "$consumer/CMakeCache.txt" || exit 1

step "configure ($compiler, shared=$shared, openmp=$openmp)"
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$compiler" \
    -DBUILD_TESTING=ON \
    -DBUILD_SHARED_LIBS="$shared" \
    -DFREERKNPU_OPENMP="$openmp" \
    -DFREERKNPU_BUILD_EXAMPLES=ON \
    -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    > "$dir/configure.log" 2>&1 || { tail -20 "$dir/configure.log"; exit 1; }

step "build"
cmake --build "$dir" -j"$jobs" > "$dir/build.log" 2>&1 \
    || { tail -20 "$dir/build.log"; exit 1; }

step "test"
(cd "$dir" && FREERKNPU_TRACE=1 ctest -R "$tests" --no-tests=error --output-on-failure --timeout 300) || exit 1

step "install and consumer"
cmake --install "$dir" --prefix "$prefix" > "$dir/install.log" 2>&1 || { tail -20 "$dir/install.log"; exit 1; }
if [ -f "$dir/install_manifest.txt" ]; then
    grep -E '\.(so|a)$' "$dir/install_manifest.txt" | sed 's/^/  library: /'
fi
cmake -S tests/consumer -B "$consumer" -DCMAKE_CXX_COMPILER="$compiler" \
    -Dfreerknpu_DIR="$prefix/lib/cmake/freerknpu" \
    > "$dir/consumer.log" 2>&1 || { tail -20 "$dir/consumer.log"; exit 1; }
cmake --build "$consumer" -j"$jobs" >> "$dir/consumer.log" 2>&1 \
    || { tail -20 "$dir/consumer.log"; exit 1; }
LD_LIBRARY_PATH="$prefix/lib" "$consumer/consumer" || exit 1
note "  [ok] consumer"
