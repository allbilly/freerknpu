#!/usr/bin/env bash

# A process may open several devices, including idle ones. Require an explicit
# zero report for CPU decode so a missing profiler cannot pass the check.
check_profile() {
    local log=$1 driver=$2 expected=$3
    awk -v driver="$driver" -v expected="$expected" '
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
            if (expected == "cpu") exit (matmuls != 0 || submissions != 0)
            exit (expected != "npu" || matmuls <= 0 || submissions <= 0)
        }
    ' "$log"
}
