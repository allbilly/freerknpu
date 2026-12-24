# Sourced by ci_perf.sh and host tests. Each invocation must emit exactly
# the advertised number of distinct shapes, including on retries.
perf_rows() {
    awk '
        function number(x) { return x ~ /^[0-9]+([.][0-9]+)?$/ && x+0 < 1e12 }
        function complete() { return expected > 0 && count == expected && header }
        /^=== / {
            if (run && !complete()) bad = 1
            run++; count = expected = header = 0
            kind = $3; prep = kind == "freerknpu-bench-prepared"
            if (!prep && kind != "freerknpu-bench") bad = 1
            next
        }
        /^\[bench\] mode=/ {
            if (expected || $2 != (prep ? "mode=prepared" : "mode=unprepared") || $3 !~ /^shapes=[1-9][0-9]*$/) bad = 1
            expected = substr($3, 8)+0; next
        }
        /^op / {
            if (header || !expected || prep != ($0 ~ /prepare_ms/)) bad = 1
            header = 1; next
        }
        /^  NPU / || /^  model=/ || /^#/ || !NF || !header { next }
        {
            if (NF != 7+prep || !number($NF) || !number($(NF-1)) || $(NF-1) <= 0 ||
                (prep && !number($6)) || $3 !~ /^[1-9][0-9]*$/ || $4 !~ /^[1-9][0-9]*$/ || $5 !~ /^[1-9][0-9]*$/) {
                print "Invalid benchmark row:", $0 > "/dev/stderr"; bad = 1; next
            }
            if (seen[run,$3,$4,$5]++) bad = 1
            count++; print kind, $3, $4, $5, $(NF-1)
        }
        END { if (bad || !complete()) exit 1 }
    ' "$@"
}

check_retry_clocks() { scripts/clock_check.sh; }

compare_latency() {
    local rows_file=$1 baseline_file=$2 drv=$3
    local failures="$build_dir/perf-$drv-failed.tsv" retry="$build_dir/bench-$drv-retry.log"
    local label m n k base mode sample i
    : > "$failures" || return 1
    : > "$retry" || return 1
    awk -v tol="$tolerance" -v failures="$failures" '
        /^#/ { next }
        NF != 5 || $5 !~ /^[0-9]+([.][0-9]+)?$/ || $5 <= 0 || $5 >= 1e12 { bad = 1; next }
        FILENAME == ARGV[1] {
            key = $1" "$2" "$3" "$4
            if (key in base) { print "Duplicate baseline:", key; bad = 1 }
            base[key] = $5; next
        }
        { key = $1" "$2" "$3" "$4
          if (key in base) {
              limit = base[key] * (1 + tol / 100)
              # Benchmark output is in tenths of a microsecond.
              if (($5 * 10) * 100 > (base[key] * 10) * (100 + tol)) {
                  printf "  [!] %s M=%s N=%s K=%s: %.1f us exceeds %.1f us (baseline %.1f, +%s%%)\n", $1, $2, $3, $4, $5, limit, base[key], tol
                  print key, base[key] >> failures
              }
              delete base[key]
          } else { print "  [!] missing baseline for", key; bad = 1 } }
        END {
            for (key in base) { print "  [!] missing result for", key; bad = 1 }
            exit bad
        }
    ' "$baseline_file" "$rows_file" || return 1
    if [ -s "$failures" ]; then
        check_retry_clocks || return 1
        local failed=0
        while read -r label m n k base; do
            mode=unprepared
            if [[ $label == freerknpu-bench-prepared ]]; then mode=prepared; fi
            sample="$build_dir/bench-$drv-$mode-$m-$n-$k.log"
            : > "$sample" || return 1
            for ((i = 0; i < repeats; i++)); do
                bench_run "$bench" "$label" "$drv" "$mode" "$sample" --m "$m" --n "$n" --k "$k" || return 1
            done
            perf_rows "$sample" | awk -v key="$label $m $n $k" -v base="$base" -v tol="$tolerance" -v count="$repeats" '
                ($1" "$2" "$3" "$4) != key { bad = 1 }
                NR == 1 || $5 < low { low = $5 }
                END {
                    if (bad || NR != count) { print "Invalid retry coverage:", key; exit 1 }
                    ok = (low * 10) * 100 <= (base * 10) * (100 + tol)
                    print "Retry:", key, low, "us", (ok ? "PASS" : "FAIL")
                    exit !ok
                }
            ' | tee -a "$retry" || failed=1
        done < "$failures"
        [ "$failed" = 0 ] || return 1
    fi
    note "  [ok] Matmul latency within allowed regression tolerance (${tolerance}%)."
}
