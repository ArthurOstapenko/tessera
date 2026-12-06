#!/bin/sh
# Prints crate line and file counts against their limits for each crate
# that holds a changed path. The counts come from stickler lint JSON.
# stdin: `git diff --numstat` lines. It also prints the net .rs lines of the diff.
# Usage: crate-headroom.sh <stickler json>...
set -eu
measures=$(mktemp)
trap 'rm -f "$measures"' EXIT
jq -r 'select(.tool == "lint") | .measures[]?
    | select(.rule == "crate-lines" or .rule == "crate-files")
    | [.rule, (.path | rtrimstr("Cargo.toml")), .value, .max] | @tsv' "$@" >"$measures"
awk -F '\t' '
function left(value, max) {
    return value <= max ? (max - value) " left" : (value - max) " over"
}
NR == FNR {
    value[$1, $2] = $3
    max[$1, $2] = $4
    dirs[$2] = 1
    next
}
{
    owner = ""
    for (dir in dirs) {
        if (index($3, dir) == 1 && length(dir) > length(owner)) owner = dir
    }
    if (owner == "") next
    touched[owner] = 1
    if ($3 ~ /\.rs$/ && $1 != "-") net[owner] += $1 - $2
}
END {
    for (dir in touched) {
        l = "crate-lines" SUBSEP dir
        f = "crate-files" SUBSEP dir
        name = dir
        sub(/\/$/, "", name)
        printf "crate %s: %d of %d lines (%s, %+d in this diff), %d of %d files (%s)\n",
            name, value[l], max[l], left(value[l], max[l]), net[dir],
            value[f], max[f], left(value[f], max[f])
    }
}' "$measures" - | sort
