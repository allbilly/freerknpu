#!/usr/bin/env bash

# A process may open several devices, including idle ones. Require an explicit
# zero report for CPU decode so a missing profiler cannot pass the check.
check_profile() {
    local log=$1 driver=$2 expected=$3
    awk -v driver="$driver" -v expected="$expected" -v cores="${FREERKNPU_ROCKET_CORES:-3}" '
        /FreeRKNPU: rocket_context_submissions=/ {
            sub(/^.*rocket_context_submissions=/, "")
            if ($0 !~ /^[0-9]+,[0-9]+,[0-9]+$/) bad = 1
            split($0, counts, ",")
            contexts++
            total += counts[1] + counts[2] + counts[3]
            if (counts[1] && counts[2] && counts[3]) wide = 1
        }
        /FreeRKNPU: driver=/ {
            sub(/^.*FreeRKNPU: driver=/, "FreeRKNPU: driver=")
            if (NF != 4 || $2 != "driver=" driver || $3 !~ /^matmuls=[0-9]+$/ || $4 !~ /^submissions=[0-9]+$/) {
                bad = 1
            }
            devices++
            matmuls += substr($3, 9)
            submissions += substr($4, 13)
        }
        END {
            if (bad || !devices) exit 1
            if (driver == "rocket" && cores == 3) {
                if (contexts != devices || total != submissions) exit 1
                if (expected == "npu" && !wide) exit 1
            }
            if (expected == "cpu") exit (matmuls != 0 || submissions != 0)
            exit (expected != "npu" || matmuls <= 0 || submissions <= 0)
        }
    ' "$log"
}
