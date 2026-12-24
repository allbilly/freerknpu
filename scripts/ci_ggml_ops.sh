#!/usr/bin/env bash
# Called with the same adapter, runtime and driver environment as test-backend-ops.
set -euo pipefail
bin=${1:?ggml binary directory}
src=${2:?llama.cpp source directory}
test_bin=${3:?scalar test executable}
export FREERKNPU_FORCE_MATMUL=1

"${CXX:-c++}" -std=c++17 -I"$src/ggml/include" tests/ggml-consumer/scalar.cpp \
    -L"$bin" -lggml -lggml-base -o "$test_bin"
if [[ ${4:-} == --build-only ]]; then
    exit 0
fi
if grep -Fxq 'GGML_BACKEND_DL:BOOL=ON' "$bin/../CMakeCache.txt"; then
    "$test_bin" "$bin"
else
    "$test_bin"
fi

# Only replace the five plain single-output cases covered above. Leave new
# layouts and widths in the upstream suite. -p uses std::regex_search.
scalar='type_a=f16,type_b=f32,m=1,n=1,k=(1|2|3|5|8),bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0'
"$bin/test-backend-ops" test -b FreeRKNPU -o MUL_MAT -p "^(?!${scalar}$)"
