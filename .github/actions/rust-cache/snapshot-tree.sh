#!/usr/bin/env bash
# Prints `<path>\t<blob-hash>` for tracked files, replacing index hashes with
# working-tree hashes for modified files.
set -euo pipefail

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

git ls-files -s | awk -F '\t' '{ split($1, a, " "); print $2 "\t" a[2] }' > "$tmp/index"
git diff --name-only > "$tmp/dirty"
if [ -s "$tmp/dirty" ]; then
    : > "$tmp/override"
    while IFS= read -r path; do
        [ -f "$path" ] || continue
        hash=$(git hash-object "$path")
        printf '%s\t%s\n' "$path" "$hash" >> "$tmp/override"
    done < "$tmp/dirty"
    awk -F '\t' '
        NR == FNR { ov[$1] = $2; next }
        { print $1 "\t" (($1 in ov) ? ov[$1] : $2) }
    ' "$tmp/override" "$tmp/index"
else
    cat "$tmp/index"
fi
