#!/usr/bin/env bash
set -euo pipefail
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }

sys=${SYS:-}
npu=$sys/sys/class/devfreq/fdab0000.npu
gpu=$sys/sys/class/devfreq/fb000000.gpu
dmc=$sys/sys/class/devfreq/dmc
cpu=$sys/sys/devices/system/cpu

npu_hz=$(tr ' ' '\n' < "$npu/available_frequencies" | sort -n | tail -1)
gpu_hz=$(tr ' ' '\n' < "$gpu/available_frequencies" | sort -n | tail -1)
dmc_hz=$(tr ' ' '\n' < "$dmc/available_frequencies" | sort -n | tail -1)
p0_hz=$(tr ' ' '\n' < "$cpu/cpufreq/policy0/scaling_available_frequencies" | sort -n | tail -1)
p4_hz=$(tr ' ' '\n' < "$cpu/cpufreq/policy4/scaling_available_frequencies" | sort -n | tail -1)
p6_hz=$(tr ' ' '\n' < "$cpu/cpufreq/policy6/scaling_available_frequencies" | sort -n | tail -1)

echo 1 > "$cpu/cpu0/cpuidle/state1/disable"
echo 1 > "$cpu/cpu1/cpuidle/state1/disable"
echo 1 > "$cpu/cpu2/cpuidle/state1/disable"
echo 1 > "$cpu/cpu3/cpuidle/state1/disable"
echo 1 > "$cpu/cpu4/cpuidle/state1/disable"
echo 1 > "$cpu/cpu5/cpuidle/state1/disable"
echo 1 > "$cpu/cpu6/cpuidle/state1/disable"
echo 1 > "$cpu/cpu7/cpuidle/state1/disable"

echo "$npu_hz" > "$npu/max_freq"
echo "$npu_hz" > "$npu/min_freq"
echo userspace > "$npu/governor"
echo "$npu_hz" > "$npu/userspace/set_freq"

echo "$gpu_hz" > "$gpu/max_freq"
echo "$gpu_hz" > "$gpu/min_freq"
echo userspace > "$gpu/governor"
echo "$gpu_hz" > "$gpu/userspace/set_freq"

echo "$dmc_hz" > "$dmc/max_freq"
echo "$dmc_hz" > "$dmc/min_freq"
echo userspace > "$dmc/governor"
echo "$dmc_hz" > "$dmc/userspace/set_freq"

echo "$p0_hz" > "$cpu/cpufreq/policy0/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy0/scaling_governor"
echo "$p4_hz" > "$cpu/cpufreq/policy4/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy4/scaling_governor"
echo "$p6_hz" > "$cpu/cpufreq/policy6/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy6/scaling_governor"

exec "$(dirname "$0")/clock_check.sh"
