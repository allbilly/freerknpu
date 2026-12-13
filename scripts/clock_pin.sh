#!/usr/bin/env bash
# Configure and verify RK3588 clocks for benchmarking.
#
# RK3588 clock-control reference (Rockchip RKNN-LLM):
# https://github.com/airockchip/rknn-llm/blob/main/scripts/fix_freq_rk3588.sh
#
# A/B testing against the vendor clock-control method showed
# comparable matmul throughput across all tested shapes
# (within 10% of baseline), despite different frequency
# constraints and CPU governors.
#
# This implementation aims for reproducible CI benchmarks:
# - Determine maximum frequencies from available frequency tables.
# - Set min_freq and max_freq to the maximum on NPU/GPU/DDR.
# - Request maximum frequencies using the userspace governors.
# - Set scaling_max_freq and the performance governor on CPU policies.
# - Disable CPU idle state 1 on all eight cores.
# - Verify clock configuration through clock_check.sh and fail on mismatch.
#
# Limitation:
# Thermal and hardware limits may still reduce actual frequencies.
#
# Example configuration (Orange Pi 5):
#
#                     0         1.0       2.0 2.4 GHz
#                     |---------|---------|---|
#   Cortex-A55 (0-3)  [##################      ] 1.800 GHz
#   Cortex-A76 (4-5)  [####################### ] 2.256 GHz
#   Cortex-A76 (6-7)  [####################### ] 2.256 GHz
#
#   Rockchip NPU      [##########              ] 1.000 GHz
#   Mali-G610 GPU     [##########              ] 1.000 GHz
#   DDR Memory (DMC)  [#####################   ] 2.112 GHz
#
#   CPU idle state 1  DISABLED (all 8 cores)
#
set -euo pipefail
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }

sys=${SYS:-}
npu=$sys/sys/class/devfreq/fdab0000.npu
gpu=$sys/sys/class/devfreq/fb000000.gpu
dmc=$sys/sys/class/devfreq/dmc
cpu=$sys/sys/devices/system/cpu

# Determine the maximum available frequency for each domain.
npu_hz=$(tr ' ' '\n' < "$npu/available_frequencies" | sort -n | tail -1)
gpu_hz=$(tr ' ' '\n' < "$gpu/available_frequencies" | sort -n | tail -1)
dmc_hz=$(tr ' ' '\n' < "$dmc/available_frequencies" | sort -n | tail -1)
p0_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy0/scaling_available_frequencies" | sort -n | tail -1)
p4_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy4/scaling_available_frequencies" | sort -n | tail -1)
p6_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy6/scaling_available_frequencies" | sort -n | tail -1)

# Disable CPU idle state 1 on all eight cores.
echo 1 > "$cpu/cpu0/cpuidle/state1/disable"
echo 1 > "$cpu/cpu1/cpuidle/state1/disable"
echo 1 > "$cpu/cpu2/cpuidle/state1/disable"
echo 1 > "$cpu/cpu3/cpuidle/state1/disable"
echo 1 > "$cpu/cpu4/cpuidle/state1/disable"
echo 1 > "$cpu/cpu5/cpuidle/state1/disable"
echo 1 > "$cpu/cpu6/cpuidle/state1/disable"
echo 1 > "$cpu/cpu7/cpuidle/state1/disable"

# NPU: constrain and request the maximum frequency.
echo "$npu_hz" > "$npu/max_freq"
echo "$npu_hz" > "$npu/min_freq"
echo userspace > "$npu/governor"
echo "$npu_hz" > "$npu/userspace/set_freq"

# GPU: constrain and request the maximum frequency.
echo "$gpu_hz" > "$gpu/max_freq"
echo "$gpu_hz" > "$gpu/min_freq"
echo userspace > "$gpu/governor"
echo "$gpu_hz" > "$gpu/userspace/set_freq"

# DDR: constrain and request the maximum frequency.
echo "$dmc_hz" > "$dmc/max_freq"
echo "$dmc_hz" > "$dmc/min_freq"
echo userspace > "$dmc/governor"
echo "$dmc_hz" > "$dmc/userspace/set_freq"

# CPU: request maximum performance on each frequency policy.
echo "$p0_khz" > "$cpu/cpufreq/policy0/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy0/scaling_governor"
echo "$p4_khz" > "$cpu/cpufreq/policy4/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy4/scaling_governor"
echo "$p6_khz" > "$cpu/cpufreq/policy6/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy6/scaling_governor"

# Verify the resulting configuration and propagate the exit status.
exec "$(dirname "$0")/clock_check.sh"
