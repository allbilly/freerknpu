#!/usr/bin/env bash
# Check FreeRKNPU formatting and shell syntax.
#
# Usage: scripts/ci_format.sh
#
# Checks tracked files for trailing whitespace, conflict markers and CRLF,
# parses shell scripts, and runs clang-format when it is installed.
#
# Exit codes: 0 passed, 1 failed.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

[ $# -eq 0 ] || { printf '[!] ci_format.sh takes no arguments\n' >&2; exit 2; }

note() { printf '%s\n' "$*"; }
die() { printf '[!] %s\n' "$*" >&2; exit 1; }

git rev-parse --is-inside-work-tree > /dev/null 2>&1 || die "not a git work tree"

# Tracked files that still exist; a staged deletion must not fail the checks.
existing() {
    local f
    while IFS= read -r -d '' f; do
        [ -f "$f" ] && printf '%s\0' "$f"
    done < <(git ls-files -z -- "$@")
    return 0
}

printf '\n[format] check\n'
git grep -nI -e '[[:blank:]]$' -e '^\(<<<<<<<\|=======\|>>>>>>>\)' -e $'\r'
[ $? = 1 ] || exit 1
existing '*.sh' '.githooks/*' | xargs -0 -r -n1 bash -n -- || exit 1
formatter=$(command -v clang-format-18 || command -v clang-format)
if [ -n "$formatter" ]; then
    existing '*.c' '*.cpp' '*.h' | xargs -0 -r "$formatter" --dry-run --Werror -- || exit 1
else
    note "  [?] clang-format not installed, skipped"
fi
note "  [ok] format"
