#!/usr/bin/env bash
set -uo pipefail

sys=${SYS:-}
npu=$sys/sys/class/devfreq/fdab0000.npu
gpu=$sys/sys/class/devfreq/fb000000.gpu
dmc=$sys/sys/class/devfreq/dmc
cpu=$sys/sys/devices/system/cpu
rc=0

npu_hz=$(tr ' ' '\n' < "$npu/available_frequencies" | sort -n | tail -1)
gpu_hz=$(tr ' ' '\n' < "$gpu/available_frequencies" | sort -n | tail -1)
dmc_hz=$(tr ' ' '\n' < "$dmc/available_frequencies" | sort -n | tail -1)
p0_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy0/scaling_available_frequencies" | sort -n | tail -1)
p4_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy4/scaling_available_frequencies" | sort -n | tail -1)
p6_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy6/scaling_available_frequencies" | sort -n | tail -1)

npu_min=$(cat "$npu/min_freq")
npu_max=$(cat "$npu/max_freq")
[ "$npu_min" = "$npu_hz" ] && [ "$npu_max" = "$npu_hz" ] || { echo "FAIL npu min=$npu_min max=$npu_max want $npu_hz"; rc=1; }

gpu_min=$(cat "$gpu/min_freq")
gpu_max=$(cat "$gpu/max_freq")
[ "$gpu_min" = "$gpu_hz" ] && [ "$gpu_max" = "$gpu_hz" ] || { echo "FAIL gpu min=$gpu_min max=$gpu_max want $gpu_hz"; rc=1; }

dmc_min=$(cat "$dmc/min_freq")
dmc_max=$(cat "$dmc/max_freq")
[ "$dmc_min" = "$dmc_hz" ] && [ "$dmc_max" = "$dmc_hz" ] || { echo "FAIL dmc min=$dmc_min max=$dmc_max want $dmc_hz"; rc=1; }

p0_cur=$(cat "$cpu/cpufreq/policy0/scaling_cur_freq")
p0_max=$(cat "$cpu/cpufreq/policy0/scaling_max_freq")
p0_gov=$(cat "$cpu/cpufreq/policy0/scaling_governor")
[ "$p0_max" = "$p0_khz" ] && [ "$p0_cur" = "$p0_max" ] && [ "$p0_gov" = performance ] || { echo "FAIL policy0 max=$p0_max want $p0_khz cur=$p0_cur gov=$p0_gov"; rc=1; }

p4_cur=$(cat "$cpu/cpufreq/policy4/scaling_cur_freq")
p4_max=$(cat "$cpu/cpufreq/policy4/scaling_max_freq")
p4_gov=$(cat "$cpu/cpufreq/policy4/scaling_governor")
[ "$p4_max" = "$p4_khz" ] && [ "$p4_cur" = "$p4_max" ] && [ "$p4_gov" = performance ] || { echo "FAIL policy4 max=$p4_max want $p4_khz cur=$p4_cur gov=$p4_gov"; rc=1; }

p6_cur=$(cat "$cpu/cpufreq/policy6/scaling_cur_freq")
p6_max=$(cat "$cpu/cpufreq/policy6/scaling_max_freq")
p6_gov=$(cat "$cpu/cpufreq/policy6/scaling_governor")
[ "$p6_max" = "$p6_khz" ] && [ "$p6_cur" = "$p6_max" ] && [ "$p6_gov" = performance ] || { echo "FAIL policy6 max=$p6_max want $p6_khz cur=$p6_cur gov=$p6_gov"; rc=1; }

[ "$(grep -l '^1$' "$cpu"/cpu{0..7}/cpuidle/state1/disable | wc -l)" = 8 ] || { echo "FAIL cpuidle"; rc=1; }

[ "$rc" -eq 0 ] && echo "All clocks pinned."
exit "$rc"
