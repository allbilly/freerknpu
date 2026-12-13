#!/usr/bin/env bash
# Verify RK3588 clock configuration for benchmarking.
#
# Verification criteria:
# - NPU/GPU/DDR: minimum and maximum frequency constraints
#   match the maximum available frequencies.
# - CPU: maximum frequency limits, reported current frequencies
#   and performance governors match the expected configuration.
# - CPU idle state 1 is disabled on all eight cores.
#
# Display reported frequencies for all six clock domains.
# Return a nonzero exit status on detected configuration mismatches.
#
# NPU/GPU/DDR current frequencies are reported for diagnostics
# and are not part of the verification criteria.
#
# Thermal and hardware limits may still reduce actual frequencies.
#
set -uo pipefail

[ $# -eq 0 ] || { printf '[!] clock_check.sh takes no arguments\n' >&2; exit 2; }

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
npu_cur=$(cat "$npu/cur_freq")
[[ $npu_hz =~ ^[1-9][0-9]*$ && $npu_min =~ ^[0-9]+$ && $npu_max =~ ^[0-9]+$ && $npu_min = "$npu_hz" && $npu_max = "$npu_hz" ]] \
    || { echo "[!] npu min=${npu_min:-<unreadable>} max=${npu_max:-<unreadable>} want ${npu_hz:-<unreadable>}"; rc=1; }

gpu_min=$(cat "$gpu/min_freq")
gpu_max=$(cat "$gpu/max_freq")
gpu_cur=$(cat "$gpu/cur_freq")
[[ $gpu_hz =~ ^[1-9][0-9]*$ && $gpu_min =~ ^[0-9]+$ && $gpu_max =~ ^[0-9]+$ && $gpu_min = "$gpu_hz" && $gpu_max = "$gpu_hz" ]] \
    || { echo "[!] gpu min=${gpu_min:-<unreadable>} max=${gpu_max:-<unreadable>} want ${gpu_hz:-<unreadable>}"; rc=1; }

dmc_min=$(cat "$dmc/min_freq")
dmc_max=$(cat "$dmc/max_freq")
dmc_cur=$(cat "$dmc/cur_freq")
[[ $dmc_hz =~ ^[1-9][0-9]*$ && $dmc_min =~ ^[0-9]+$ && $dmc_max =~ ^[0-9]+$ && $dmc_min = "$dmc_hz" && $dmc_max = "$dmc_hz" ]] \
    || { echo "[!] dmc min=${dmc_min:-<unreadable>} max=${dmc_max:-<unreadable>} want ${dmc_hz:-<unreadable>}"; rc=1; }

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

awk -v npu="$npu_cur" -v gpu="$gpu_cur" -v dmc="$dmc_cur" -v p0="$p0_cur" -v p4="$p4_cur" -v p6="$p6_cur" '
function bar(v, scale,    n, s) {
    n = int(v / scale + 0.5)
    if (n > 24) n = 24
    s = sprintf("%" n "s", "")
    gsub(/ /, "#", s)
    return sprintf("[%-24s]", s)
}
BEGIN {
    printf "  %-8s %s %6.3f GHz\n", "NPU", bar(npu, 1e8), npu / 1e9
    printf "  %-8s %s %6.3f GHz\n", "GPU", bar(gpu, 1e8), gpu / 1e9
    printf "  %-8s %s %6.3f GHz\n", "DMC", bar(dmc, 1e8), dmc / 1e9
    printf "  %-8s %s %6.3f GHz\n", "A55 0-3", bar(p0, 1e5), p0 / 1e6
    printf "  %-8s %s %6.3f GHz\n", "A76 4-5", bar(p4, 1e5), p4 / 1e6
    printf "  %-8s %s %6.3f GHz\n", "A76 6-7", bar(p6, 1e5), p6 / 1e6
}'

[ "$rc" -eq 0 ] && echo "[ok] Clock configuration verified."
exit "$rc"
