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
# - Vendor rknpu: set min_freq and max_freq to the maximum on NPU/GPU/DDR.
# - Stock mainline rocket: no NPU clock control; leave the rate unchanged and
#   verify the actual clock through clock_check.sh.
# - Patched mainline rocket: hold the three NPU cores runtime-active and
#   require rocket_npu_clk_hz to be at least 600 MHz.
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
rocket_param=$sys/sys/module/rocket/parameters/rocket_npu_clk_hz
rocket_driver=$sys/sys/bus/platform/drivers/rocket
rocket_devices=(
    "$sys/sys/bus/platform/devices/fdab0000.npu"
    "$sys/sys/bus/platform/devices/fdac0000.npu"
    "$sys/sys/bus/platform/devices/fdad0000.npu"
)
rocket_min_hz=${FREERKNPU_ROCKET_NPU_HZ:-600000000}
mainline=0
rocket_control=none

rocket_bound=0
for d in "${rocket_devices[@]}"; do
    if [ -e "$rocket_driver/${d##*/}" ]; then
        rocket_bound=1
    fi
done
if [ ! -e "$npu" ] && [ "$rocket_bound" = 1 ]; then
    mainline=1
    [ -e "$rocket_param" ] && rocket_control=param
fi

# Determine the maximum available frequency for each domain.
npu_hz=
if [ "$mainline" = 1 ]; then
    if [ "$rocket_control" = param ]; then
        npu_hz=$(cat "$rocket_param" 2>/dev/null || true)
        if [[ ! $npu_hz =~ ^[1-9][0-9]*$ ]]; then
            echo "[!] rocket_npu_clk_hz is unreadable; reload the patched rocket module" >&2
            exit 1
        fi
        if [ "$npu_hz" -lt "$rocket_min_hz" ]; then
            echo "[!] rocket_npu_clk_hz=$npu_hz, want >= $rocket_min_hz" >&2
            exit 1
        fi
    fi
else
    npu_hz=$(tr ' ' '\n' < "$npu/available_frequencies" | sort -n | tail -1)
fi
gpu_hz=
if [ -e "$gpu" ]; then
    gpu_hz=$(tr ' ' '\n' < "$gpu/available_frequencies" | sort -n | tail -1)
fi
dmc_hz=
if [ -e "$dmc" ]; then
    dmc_hz=$(tr ' ' '\n' < "$dmc/available_frequencies" | sort -n | tail -1)
fi
p0_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy0/scaling_available_frequencies" | sort -n | tail -1)
p4_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy4/scaling_available_frequencies" | sort -n | tail -1)
p6_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy6/scaling_available_frequencies" | sort -n | tail -1)

# Disable CPU idle state 1 on all eight cores.
for c in "$cpu"/cpu{0..7}/cpuidle/state1/disable; do
    if [ -w "$c" ]; then
        echo 1 > "$c"
    fi
done

pin_devfreq() { # device label hz
    local dev=$1 label=$2 hz=$3
    if [ -w "$dev/userspace/set_freq" ]; then
        echo "$hz" > "$dev/max_freq"
        echo "$hz" > "$dev/min_freq"
        echo userspace > "$dev/governor"
        echo "$hz" > "$dev/userspace/set_freq"
    else
        # Mainline GPU devfreq only exposes simple_ondemand; pinning both
        # limits keeps it at the maximum without a userspace governor.
        echo "$hz" > "$dev/max_freq"
        echo "$hz" > "$dev/min_freq"
        echo "  $label: min=max=$hz (no userspace governor)"
    fi
}

if [ "$mainline" = 1 ]; then
    if [ "$rocket_control" = param ]; then
        # Hold all three cores runtime-active so rocket does not park the shared
        # NPU clock at 200 MHz between calls. The module parameter is applied on
        # runtime-resume; clock_check.sh verifies both the request and the state.
        for d in "${rocket_devices[@]}"; do
            if [ -w "$d/power/control" ]; then
                echo on > "$d/power/control"
                if [ -w "$d/power/autosuspend_delay_ms" ]; then
                    echo -1 > "$d/power/autosuspend_delay_ms"
                fi
            fi
        done
    else
        echo "  NPU: stock rocket; no software clock control, leaving the rate unchanged."
    fi
else
    # NPU: constrain and request the maximum frequency.
    pin_devfreq "$npu" NPU "$npu_hz"
fi

# GPU: constrain and request the maximum frequency when devfreq exists.
if [ -n "$gpu_hz" ]; then
    pin_devfreq "$gpu" GPU "$gpu_hz"
else
    echo "  GPU: no GPU devfreq on this kernel; skipped."
fi

# DDR: constrain and request the maximum frequency when devfreq exists.
if [ -n "$dmc_hz" ]; then
    pin_devfreq "$dmc" DDR "$dmc_hz"
else
    echo "  DDR: no dmc devfreq on this kernel; skipped."
fi

# CPU: request maximum performance on each frequency policy.
echo "$p0_khz" > "$cpu/cpufreq/policy0/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy0/scaling_governor"
echo "$p4_khz" > "$cpu/cpufreq/policy4/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy4/scaling_governor"
echo "$p6_khz" > "$cpu/cpufreq/policy6/scaling_max_freq"
echo performance > "$cpu/cpufreq/policy6/scaling_governor"

# Verify the resulting configuration and propagate the exit status.
exec "$(dirname "$0")/clock_check.sh"
