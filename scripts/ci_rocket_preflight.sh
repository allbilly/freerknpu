#!/usr/bin/env bash
# Read-only check for patched Rocket. The performance gate still validates
# the active session clock, complete baseline metadata and measured timings.
set -euo pipefail
module=/sys/module/rocket
params=$module/parameters
baseline=$HOME/.local/state/freerknpu/rocket-patched.tsv
errors=()
for param in rocket_retain_vm rocket_sync_batch; do
    if [[ ! -r $params/$param ]] || ! grep -qxE 'Y|1' "$params/$param"; then
        errors+=("Patched Rocket requires $param=1 (missing or disabled).")
    fi
done
hz=${FREERKNPU_ROCKET_NPU_HZ:-1000000000}
if [[ ! -r $params/rocket_npu_clk_hz ]] || ! grep -Fxq "$hz" "$params/rocket_npu_clk_hz"; then
    errors+=("Expected rocket_npu_clk_hz=$hz.")
fi
id=$(od -An -tx1 -v -j16 "$module/notes/.note.gnu.build-id" | tr -d ' \n') || id=
revision=$(cat "$module/version" 2>/dev/null || true)
# The qualified synchronous module predates MODULE_VERSION. Only this
# specific build has a recorded source revision; never infer one from HEAD.
if [[ -z $revision && $id == aa8061aabb7c09d5296cccd70f618f6651a9f953 ]]; then
    revision=ee750f36c88a876274a1a7750d77822ae3851ba9
fi
source_link="Unknown (no recorded clean revision)"
if [[ $revision =~ ^[0-9a-f]{40}$ ]]; then
    source_link="[$revision](https://github.com/allbilly/rocket_driver/commit/$revision)"
elif [[ $revision == *-dirty ]]; then
    source_link="Modified checkout (dirty)"
fi
{
    printf '### Patched Rocket driver\n\n'
    printf '| Source commit | Kernel | Requested clock | ELF build ID |\n'
    printf '|:---|:---|---:|:---|\n'
    printf '| %s | `%s` | %s Hz | `%s` |\n\n' "$source_link" "$(uname -r)" "$hz" "${id:-unknown}"
} | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
if [[ -z $id ]]; then
    errors+=("Cannot identify the loaded Rocket module.")
elif [[ ${1:-none} != rocket-patched && ${1:-none} != both ]]; then
    if [[ ! -r $baseline ]]; then
        errors+=("Missing $baseline for Rocket build $id.")
    else
        header=$(head -1 "$baseline")
        if [[ " $header " != *" rocket_build_id=$id "* ]]; then
            errors+=("Loaded Rocket build $id does not match $baseline. A maintainer must review the baseline.")
        fi
    fi
fi
if (( ${#errors[@]} )); then
    printf '::error::%s\n' "${errors[@]}" >&2
    if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
        printf '### Patched Rocket preflight failed\n\n' >> "$GITHUB_STEP_SUMMARY"
        printf -- '- %s\n' "${errors[@]}" >> "$GITHUB_STEP_SUMMARY"
    fi
    exit 1
fi
echo "Patched Rocket preflight passed: build $id, requested clock $hz Hz."
