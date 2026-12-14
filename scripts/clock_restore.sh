#!/usr/bin/env bash
# Restore the Orange Pi 5 clock and CPU idle defaults.
set -euo pipefail

[ $# -eq 0 ] || { printf '[!] clock_restore.sh takes no arguments\n' >&2; exit 2; }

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
mainline=0

rocket_bound=0
for d in "${rocket_devices[@]}"; do
    if [ -e "$rocket_driver/${d##*/}" ]; then
        rocket_bound=1
    fi
done
if [ ! -e "$npu" ] && [ "$rocket_bound" = 1 ]; then
    mainline=1
fi

sorted_freqs() {
    tr -s '[:space:]' '\n' < "$1" | grep -E '^[0-9]+$' | sort -n
}

restore_cpu_gov() {
    local policy=$1 gov
    local avail
    avail=$(cat "$policy/scaling_available_governors" 2>/dev/null || true)
    for gov in ondemand schedutil; do
        case " $avail " in
            *" $gov "*)
                echo "$gov" > "$policy/scaling_governor"
                return 0
                ;;
        esac
    done
    echo "  ${policy##*/}: neither ondemand nor schedutil available; leaving governor unchanged."
}

gpu_min=
gpu_max=
if [ -e "$gpu" ]; then
    gpu_min=$(sorted_freqs "$gpu/available_frequencies" | head -1)
    gpu_max=$(sorted_freqs "$gpu/available_frequencies" | tail -1)
fi
dmc_min=
dmc_max=
if [ -e "$dmc" ]; then
    dmc_min=$(sorted_freqs "$dmc/available_frequencies" | head -1)
    dmc_max=$(sorted_freqs "$dmc/available_frequencies" | tail -1)
fi
p0_max=$(sorted_freqs "$cpu/cpufreq/policy0/scaling_available_frequencies" | tail -1)
p4_max=$(sorted_freqs "$cpu/cpufreq/policy4/scaling_available_frequencies" | tail -1)
p6_max=$(sorted_freqs "$cpu/cpufreq/policy6/scaling_available_frequencies" | tail -1)

if [ "$mainline" = 1 ]; then
    for d in "${rocket_devices[@]}"; do
        if [ -w "$d/power/control" ]; then
            echo auto > "$d/power/control"
        fi
        if [ -w "$d/power/autosuspend_delay_ms" ]; then
            echo 1000 > "$d/power/autosuspend_delay_ms"
        fi
    done
    if [ -w "$rocket_param" ]; then
        echo 0 > "$rocket_param"
    fi
else
    if [ -e "$npu" ]; then
        npu_min=$(sorted_freqs "$npu/available_frequencies" | head -1)
        npu_max=$(sorted_freqs "$npu/available_frequencies" | tail -1)
        echo rknpu_ondemand > "$npu/governor"
        echo "$npu_min" > "$npu/min_freq"
        echo "$npu_max" > "$npu/max_freq"
    else
        echo "  NPU: no devfreq device and no rocket driver; skipped."
    fi
fi

if [ -n "$gpu_min" ]; then
    echo simple_ondemand > "$gpu/governor"
    echo "$gpu_min" > "$gpu/min_freq"
    echo "$gpu_max" > "$gpu/max_freq"
else
    echo "  GPU: no GPU devfreq on this kernel; skipped."
fi

if [ -n "$dmc_min" ]; then
    echo dmc_ondemand > "$dmc/governor"
    echo "$dmc_min" > "$dmc/min_freq"
    echo "$dmc_max" > "$dmc/max_freq"
fi

restore_cpu_gov "$cpu/cpufreq/policy0"
echo "$p0_max" > "$cpu/cpufreq/policy0/scaling_max_freq"
restore_cpu_gov "$cpu/cpufreq/policy4"
echo "$p4_max" > "$cpu/cpufreq/policy4/scaling_max_freq"
restore_cpu_gov "$cpu/cpufreq/policy6"
echo "$p6_max" > "$cpu/cpufreq/policy6/scaling_max_freq"

for c in "$cpu"/cpu{0..7}/cpuidle/state1/disable; do
    if [ -w "$c" ]; then
        echo 0 > "$c"
    fi
done
