#!/bin/sh
# Usage: lint-ratchet.sh BASE HEAD
# Exits 0 when HEAD differs from BASE, two copies of lint.toml or of an
# allow.toml, only by changes that make the rules stricter:
# - a crate_test_limits or line_limits row whose max goes down and stays
#   at or above the default. Its reason may change.
# - such a row removed, if its max was at or above the default.
# - entries removed from file_type_exceptions, allowed_type_copies,
#   kernel_text.allow or pairs.
# The default for crate_test_limits is max_crate_test_percent. For
# line_limits it is max_crate_lines for a path ending in / and
# max_file_lines for others.
# All other lines must not change. A line the parser does not know,
# such as a table header or a multi-line string outside an entry,
# exits 1, as does any other change.
set -eu
[ $# -eq 2 ] || {
    echo "usage: $0 BASE HEAD" >&2
    exit 2
}
exec awk '
function fail(why) {
    print "lint-ratchet: " FILENAME ":" FNR ": " why >"/dev/stderr"
    bad = 1
    exit 1
}
function nope(why) {
    print "lint-ratchet: " why >"/dev/stderr"
    bad = 1
    exit 1
}
function rem() { r[f, ++nr[f]] = $0 }
function cap_row(    rest, p) {
    rest = substr($0, length("    { path = \"") + 1)
    p = substr(rest, 1, index(rest, "\"") - 1)
    rest = substr(rest, length(p "\", max = ") + 1)
    if ((f, arr, p) in cap) fail("repeated path " p)
    cap[f, arr, p] = substr(rest, 1, index(rest, ",") - 1) + 0
    cp[f, arr, ++nc[f, arr]] = p
}
function allow_row(text) {
    if (!((f, arr, text) in al)) {
        ka[f, ++na[f]] = arr
        kt[f, na[f]] = text
    }
    al[f, arr, text]++
}
function floor_of(a, p,    k) {
    k = "max_crate_test_percent"
    if (a == "line_limits") k = p ~ /\/$/ ? "max_crate_lines" : "max_file_lines"
    if (nd[1, k] != 1) nope("no single " k " line")
    return def[1, k]
}
BEGIN {
    S = "\034"
    kind["crate_test_limits"] = "cap"
    kind["line_limits"] = "cap"
    kind["file_type_exceptions"] = "allow"
    kind["allowed_type_copies"] = "allow"
    kind["kernel_text.allow"] = "allow"
    kind["pairs"] = "allow"
    str = "\"[^\"\\\\]*\""
    cap_line = "^    [{] path = " str ", max = [0-9]+, reason = " str " [}],$"
    cap_open = "^    [{] path = " str ", max = [0-9]+, reason = \"\"\"\\\\$"
    allow_line = "^    (" str "|\\[" str "(, " str ")*\\]|[{] path = " str ", reason = " str " [}]),$"
    allow_open = "^    [{] path = " str ", reason = \"\"\"\\\\$"
}
FNR == 1 {
    if (arr != "" || blk != "") nope("file " f " ends inside an array")
    f++
}
index($0, S) { fail("control character") }
blk != "" {
    blk = blk S $0
    if (!index($0, "\"\"\"")) next
    pre = $0
    if (!sub(/""" },$/, "", pre) || index(pre, "\"\"\"") || pre ~ /\\$/) fail("bad end of string")
    if (kind[arr] == "allow") allow_row(blk)
    blk = ""
    next
}
arr != "" && $0 == "]" { arr = ""; rem(); next }
arr != "" && kind[arr] == "cap" && $0 ~ cap_line { cap_row(); next }
arr != "" && kind[arr] == "cap" && $0 ~ cap_open { cap_row(); blk = $0; next }
arr != "" && kind[arr] == "allow" && $0 ~ allow_line { allow_row($0); next }
arr != "" && kind[arr] == "allow" && $0 ~ allow_open { blk = $0; next }
/"""|\047\047\047/ { fail("multi-line string outside an entry") }
/^\[/ { fail("table header") }
arr == "" && /^[A-Za-z0-9_.]+ = \[$/ {
    name = $0
    sub(/ = \[$/, "", name)
    if (name in kind) {
        if ((f, name) in seen) fail("repeated array " name)
        seen[f, name] = 1
        arr = name
    }
}
arr == "" && /^max_(crate_test_percent|crate_lines|file_lines) = [0-9]+$/ {
    split($0, kv, " = ")
    def[f, kv[1]] = kv[2] + 0
    nd[f, kv[1]]++
}
{ rem() }
END {
    if (bad) exit 1
    if (f != 2) nope("expected two files")
    if (arr != "" || blk != "") nope("head ends inside an array")
    if (nr[1] != nr[2]) nope("lines outside entries differ")
    for (i = 1; i <= nr[1]; i++)
        if (r[1, i] != r[2, i]) nope("line differs: " r[2, i])
    for (i = 1; i <= na[2]; i++)
        if (al[2, ka[2, i], kt[2, i]] > al[1, ka[2, i], kt[2, i]]) nope("entry added to " ka[2, i])
    for (a in kind) {
        if (kind[a] != "cap") continue
        for (i = 1; i <= nc[2, a]; i++) {
            p = cp[2, a, i]
            if (!((1, a, p) in cap)) nope("new row in " a ": " p)
            if (cap[2, a, p] > cap[1, a, p]) nope("raised " a " row " p)
            if (cap[2, a, p] < cap[1, a, p] && cap[2, a, p] < floor_of(a, p))
                nope("lowered " a " row " p " below the default")
        }
        for (i = 1; i <= nc[1, a]; i++) {
            p = cp[1, a, i]
            if (!((2, a, p) in cap) && cap[1, a, p] < floor_of(a, p))
                nope("removed " a " row " p " below the default")
        }
    }
}
' "$1" "$2"
