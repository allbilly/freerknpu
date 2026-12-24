#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/ci_perf_gate.sh
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
bench=mock repeats=3 tolerance=10 calls=0
note() { :; }
check_retry_clocks() { return 0; }
reject() {
    if "$@"; then echo "Unexpected success: $*" >&2; exit 1; fi
}
sample() {
    printf '=== now freerknpu-bench rocket\n[bench] mode=unprepared shapes=1\nop M N K us/call GFLOPS\n'
    echo "single op 1 2 3 $1 1.0"
}
bench_run() {
    calls=$((calls + 1))
    sample "${samples[calls-1]}" >> "$5"
}
for value in NaN inf 0 -1 1.2.3 . 1e999; do
    reject perf_rows < <(sample "$value")
done
reject perf_rows < <(sample 10 | sed 's/shapes=1/shapes=2/')
reject perf_rows < <(sample 10 | sed 's/shapes=1/shapes=2/; $p')
prepared() {
    printf '=== now freerknpu-bench-prepared rocket\n[bench] mode=prepared shapes=1\n'
    printf 'op M N K prepare_ms us/call GFLOPS\nsingle op 1 2 3 %s 42.1 1.0\n' "$1"
}
[[ $(prepared 0.001 | perf_rows) == 'freerknpu-bench-prepared 1 2 3 42.1' ]]
reject perf_rows < <(prepared NaN)
base=$build_dir/base
rows=$build_dir/rows
sample 100 | perf_rows > "$base"
sample 110 | perf_rows > "$rows"
gate() { compare_latency "$rows" "$base" rocket; }
gate
[[ $calls == 0 ]]
sed 's/1 2 3/1 2 4/' "$base" > "$rows"
reject gate
cat "$base" "$base" > "$rows"
reject gate
sample 110.1 | perf_rows > "$rows"
samples=(120 110 130)
gate
[[ $calls == 3 ]]
calls=0 samples=(120 110.1 130)
reject gate
[[ $calls == 3 ]]
calls=0 samples=(100 NaN 100)
reject gate
[[ $calls == 3 ]]
