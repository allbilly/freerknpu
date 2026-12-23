#!/usr/bin/env bash
# Verify RK3588 clock configuration for benchmarking.
#
# Verification criteria:
# - Vendor rknpu: NPU/GPU/DDR minimum and maximum frequency constraints
#   match the maximum available frequencies.
# - Mainline rocket: there is no NPU devfreq node. Stock Rocket has no NPU
#   clock control; patched Rocket exposes rocket_npu_clk_hz. In both cases the
#   actual NPU rate is read from the clock framework debugfs, and GPU/DDR are
#   checked only when their devfreq nodes exist.
# - CPU: maximum frequency limits, reported current frequencies
#   and performance governors match the expected configuration.
# - CPU idle state 1 is disabled on all eight cores.
#
# Display reported frequencies for all six clock domains.
# Return a nonzero exit status on detected configuration mismatches.
#
# Reading the actual mainline NPU rate needs root and a mounted debugfs. The
# unprivileged stock Rocket preflight accepts a labeled fixed DT rate instead.
# Patched Rocket reports the active session rate via sysfs or root debugfs.
#
# Thermal and hardware limits may still reduce actual frequencies.
#
set -uo pipefail

[ $# -eq 0 ] || { printf '[!] clock_check.sh takes no arguments\n' >&2; exit 2; }

sys=${SYS:-}
debugfs=${DEBUGFS:-$sys/sys/kernel/debug}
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
rocket_target_hz=${FREERKNPU_ROCKET_NPU_HZ:-1000000000}
rc=0
mainline=0
rocket_control=none
npu_cur=
npu_source=actual
dmc_cur=
dt_npu_rate=${sys:-}/proc/device-tree/npu@fdab0000/assigned-clock-rates

npu_dt_hz() {
    od -An -tu4 --endian=big "$dt_npu_rate" 2>/dev/null | tr -d ' \n'
}

npu_actual_hz() {
    local summary=$debugfs/clk/clk_summary rate=
    if [ "$mainline" != 1 ]; then
        cat "$npu/cur_freq" 2>/dev/null
        return
    fi
    if [ -r "$summary" ]; then
        # clk_summary: name enable prepare protect rate accuracy phase duty ...
        # Prefer the SCMI compute clock, never a bus/gate or the DSU clock.
        # If the provider exposes a generic clock name, use the consumer line
        # for fdab0000.npu and take the clock line immediately above it.
        rate=$(awk '
            $0 ~ /fdab0000\.npu/ && prev != "" { print prev_rate; exit }
            NF >= 5 && $5 ~ /^[0-9]+$/ {
                prev = $0; prev_rate = $5
                if ($1 ~ /npu/ && $1 !~ /(aclk|hclk|pclk|dsu|root|qos)/) {
                    print $5; exit
                }
            }
        ' "$summary")
    fi
    if [ -z "$rate" ]; then
        for d in "$debugfs"/clk/*npu*; do
            [ -r "$d/clk_rate" ] || continue
            case ${d##*/} in
                *aclk*|*hclk*|*pclk*|*dsu*|*root*|*qos*) continue ;;
            esac
            rate=$(cat "$d/clk_rate" 2>/dev/null)
            [ -n "$rate" ] && break
        done
    fi
    printf '%s\n' "$rate"
}

# Detect Rocket through the bound platform driver, not through the presence of
# a patched-module parameter. A stock module has no rocket_npu_clk_hz.
rocket_bound=0
for dev in "${rocket_devices[@]}"; do
    [ -e "$rocket_driver/${dev##*/}" ] && rocket_bound=1
done
if [ ! -e "$npu" ] && [ "$rocket_bound" = 1 ]; then
    mainline=1
    [ -e "$rocket_param" ] && rocket_control=param
fi

if [ "$mainline" = 1 ]; then
    if [ "$rocket_control" = param ]; then
        npu_hz=$(cat "$rocket_param" 2>/dev/null)
        if [[ ! $npu_hz =~ ^[1-9][0-9]*$ || $npu_hz != "$rocket_target_hz" ]]; then
            echo "[!] rocket_npu_clk_hz=${npu_hz:-unavailable} want $rocket_target_hz"
            exit 1
        fi
        # Last close parks the clock even with power/control=on.
        accel=$sys/dev/accel/accel0
        [[ -e $accel ]] && exec {rocket_fd}<>"$accel" || {
            echo "[!] cannot open $accel for Rocket clock verification"
            exit 1
        }
        active_rate=${rocket_param%/*}/rocket_active_clk_hz
        if [ -e "$active_rate" ]; then
            npu_actual=$(cat "$active_rate")
        else
            npu_actual=$(npu_actual_hz)
        fi
        exec {rocket_fd}>&-
    else
        npu_actual=$(npu_actual_hz)
    fi
    if [[ ! $npu_actual =~ ^[1-9][0-9]*$ ]]; then
        if [ "$rocket_control" = none ]; then
            # Stock Rocket has no NPU clock control, so the rate cannot move
            # from the device-tree assignment. Reading it back needs root;
            # accept the fixed DT rate for unprivileged CI and label it as such.
            dt_hz=$(npu_dt_hz)
            if [[ $dt_hz =~ ^[1-9][0-9]*$ ]]; then
                echo "  [i] debugfs NPU rate unreadable unprivileged; stock Rocket fixed by DT at ${dt_hz} Hz"
                npu_actual=$dt_hz
                npu_source=dt
            else
                echo "[!] actual NPU clock unavailable and no DT assigned rate; run as root with debugfs mounted ($debugfs/clk)"
                rc=1
            fi
        else
            echo "[!] patched Rocket requires rocket_active_clk_hz or readable debugfs ($debugfs/clk)"
            rc=1
        fi
    fi
    if [ "$rocket_control" = param ]; then
        if [[ $npu_actual != "$rocket_target_hz" ]]; then
            echo "[!] active NPU clock=${npu_actual:-unavailable} want ${rocket_target_hz}"
            rc=1
        fi
        for dev in "${rocket_devices[@]}"; do
            [ -e "$rocket_driver/${dev##*/}" ] || { echo "[!] ${dev##*/} not bound to Rocket"; rc=1; }
            control=$(cat "$dev/power/control" 2>/dev/null)
            status=$(cat "$dev/power/runtime_status" 2>/dev/null)
            [[ $control = on && $status = active ]] \
                || { echo "[!] ${dev##*/} power/control=${control:-<unreadable>} runtime_status=${status:-<unreadable>} want on/active"; rc=1; }
        done
    fi
    npu_cur=$npu_actual
else
    npu_hz=$(tr ' ' '\n' < "$npu/available_frequencies" | sort -n | tail -1)
    npu_min=$(cat "$npu/min_freq")
    npu_max=$(cat "$npu/max_freq")
    npu_cur=$(cat "$npu/cur_freq")
    [[ $npu_hz =~ ^[1-9][0-9]*$ && $npu_min =~ ^[0-9]+$ && $npu_max =~ ^[0-9]+$ && $npu_min = "$npu_hz" && $npu_max = "$npu_hz" ]] \
        || { echo "[!] npu min=${npu_min:-<unreadable>} max=${npu_max:-<unreadable>} want ${npu_hz:-<unreadable>}"; rc=1; }
fi

if [ -e "$gpu" ]; then
    gpu_hz=$(tr ' ' '\n' < "$gpu/available_frequencies" | sort -n | tail -1)
    gpu_min=$(cat "$gpu/min_freq")
    gpu_max=$(cat "$gpu/max_freq")
    gpu_cur=$(cat "$gpu/cur_freq")
    [[ $gpu_hz =~ ^[1-9][0-9]*$ && $gpu_min =~ ^[0-9]+$ && $gpu_max =~ ^[0-9]+$ && $gpu_min = "$gpu_hz" && $gpu_max = "$gpu_hz" ]] \
        || { echo "[!] gpu min=${gpu_min:-<unreadable>} max=${gpu_max:-<unreadable>} want ${gpu_hz:-<unreadable>}"; rc=1; }
else
    gpu_cur=
    echo "  [i] no GPU devfreq on this kernel; GPU clock not verified"
fi

if [ -e "$dmc" ]; then
    dmc_hz=$(tr ' ' '\n' < "$dmc/available_frequencies" | sort -n | tail -1)
    dmc_min=$(cat "$dmc/min_freq")
    dmc_max=$(cat "$dmc/max_freq")
    dmc_cur=$(cat "$dmc/cur_freq")
    [[ $dmc_hz =~ ^[1-9][0-9]*$ && $dmc_min =~ ^[0-9]+$ && $dmc_max =~ ^[0-9]+$ && $dmc_min = "$dmc_hz" && $dmc_max = "$dmc_hz" ]] \
        || { echo "[!] dmc min=${dmc_min:-<unreadable>} max=${dmc_max:-<unreadable>} want ${dmc_hz:-<unreadable>}"; rc=1; }
elif [ "$mainline" = 1 ]; then
    echo "  [i] no DMC devfreq on this kernel; DDR clock not verified"
else
    dmc_hz=$(tr ' ' '\n' < "$dmc/available_frequencies" | sort -n | tail -1)
    echo "[!] dmc min=<unreadable> max=<unreadable> want ${dmc_hz:-<unreadable>}"
    rc=1
fi

p0_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy0/scaling_available_frequencies" | sort -n | tail -1)
p4_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy4/scaling_available_frequencies" | sort -n | tail -1)
p6_khz=$(tr ' ' '\n' < "$cpu/cpufreq/policy6/scaling_available_frequencies" | sort -n | tail -1)

p0_cur=$(cat "$cpu/cpufreq/policy0/scaling_cur_freq")
p0_max=$(cat "$cpu/cpufreq/policy0/scaling_max_freq")
p0_gov=$(cat "$cpu/cpufreq/policy0/scaling_governor")
[[ $p0_khz =~ ^[1-9][0-9]*$ && $p0_max =~ ^[0-9]+$ && $p0_cur =~ ^[0-9]+$ && $p0_max = "$p0_khz" && $p0_cur = "$p0_max" && $p0_gov = performance ]] \
    || { echo "[!] policy0 max=${p0_max:-<unreadable>} cur=${p0_cur:-<unreadable>} gov=${p0_gov:-<unreadable>} want ${p0_khz:-<unreadable>}"; rc=1; }

p4_cur=$(cat "$cpu/cpufreq/policy4/scaling_cur_freq")
p4_max=$(cat "$cpu/cpufreq/policy4/scaling_max_freq")
p4_gov=$(cat "$cpu/cpufreq/policy4/scaling_governor")
[[ $p4_khz =~ ^[1-9][0-9]*$ && $p4_max =~ ^[0-9]+$ && $p4_cur =~ ^[0-9]+$ && $p4_max = "$p4_khz" && $p4_cur = "$p4_max" && $p4_gov = performance ]] \
    || { echo "[!] policy4 max=${p4_max:-<unreadable>} cur=${p4_cur:-<unreadable>} gov=${p4_gov:-<unreadable>} want ${p4_khz:-<unreadable>}"; rc=1; }

p6_cur=$(cat "$cpu/cpufreq/policy6/scaling_cur_freq")
p6_max=$(cat "$cpu/cpufreq/policy6/scaling_max_freq")
p6_gov=$(cat "$cpu/cpufreq/policy6/scaling_governor")
[[ $p6_khz =~ ^[1-9][0-9]*$ && $p6_max =~ ^[0-9]+$ && $p6_cur =~ ^[0-9]+$ && $p6_max = "$p6_khz" && $p6_cur = "$p6_max" && $p6_gov = performance ]] \
    || { echo "[!] policy6 max=${p6_max:-<unreadable>} cur=${p6_cur:-<unreadable>} gov=${p6_gov:-<unreadable>} want ${p6_khz:-<unreadable>}"; rc=1; }

[ "$(grep -l '^1$' "$cpu"/cpu{0..7}/cpuidle/state1/disable | wc -l)" = 8 ] || { echo "[!] cpuidle"; rc=1; }

awk -v npu="$npu_cur" -v npu_mainline="$mainline" -v npu_source="$npu_source" \
    -v gpu="$gpu_cur" -v dmc="$dmc_cur" \
    -v p0="$p0_cur" -v p4="$p4_cur" -v p6="$p6_cur" '
function bar(v, scale,    n, s) {
    n = int(v / scale + 0.5)
    if (n > 24) n = 24
    s = sprintf("%" n "s", "")
    gsub(/ /, "#", s)
    return sprintf("[%-24s]", s)
}
function ghz(v) { return v == "" ? "     n/a" : sprintf("%6.3f GHz", v / 1e9) }
BEGIN {
    if (npu == "")
        printf "  %-8s %s %s\n", "NPU", bar(0, 1e8), "     n/a"
    else
        printf "  %-8s %s %s%s\n", "NPU", bar(npu, 1e8), ghz(npu), \
            npu_mainline ? (npu_source == "dt" ? " (fixed, DT)" : " (actual)") : ""
    printf "  %-8s %s %s\n", "GPU", bar(gpu, 1e8), ghz(gpu)
    printf "  %-8s %s %s\n", "DMC", bar(dmc, 1e8), ghz(dmc)
    printf "  %-8s %s %6.3f GHz\n", "A55 0-3", bar(p0, 1e5), p0 / 1e6
    printf "  %-8s %s %6.3f GHz\n", "A76 4-5", bar(p4, 1e5), p4 / 1e6
    printf "  %-8s %s %6.3f GHz\n", "A76 6-7", bar(p6, 1e5), p6 / 1e6
}'
if [ "$mainline" = 1 ]; then
    if [ "$rocket_control" = param ]; then
        echo "  [i] mainline rocket: actual NPU clock=${npu_actual:-unavailable}, requested=$(cat "$rocket_param" 2>/dev/null)"
    elif [ "$npu_source" = dt ]; then
        echo "  [i] stock rocket: no NPU clock control; fixed DT rate ${npu_actual} Hz, debugfs actual needs root"
    else
        echo "  [i] stock rocket: no NPU clock control; actual rate read from debugfs"
    fi
fi

[ "$rc" -eq 0 ] && echo "[ok] Clock configuration verified."
exit "$rc"
