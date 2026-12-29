#!/usr/bin/env bash
# Runs tools/scripts/lint-ratchet.sh and its use in protected.sh on small lint files.
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat >"$work/base" <<'EOF'
max_file_lines = 1000
max_crate_lines = 15000
max_crate_test_percent = 15
crate_test_limits = [
    { path = "a/", max = 20, reason = "Measured 20. Target 15." },
    { path = "b/", max = 3, reason = "Frozen at measured 3." },
]
file_type_exceptions = [
    { path = "Dockerfile", reason = """\
Docker reads only this file format.""" },
]
kernel_text.allow = [
    "x.rs",
]
EOF

status=0
# check <want> <name> <sed script>: edits a copy of base and runs the check.
check() {
    sed "$3" "$work/base" >"$work/head"
    got=pass
    "$scripts/lint-ratchet.sh" "$work/base" "$work/head" 2>/dev/null || got=fail
    if [ "$got" != "$1" ]; then
        echo "FAIL [$2]: want $1, got $got" >&2
        status=1
    fi
}

check pass lower 's|max = 20, reason = "Measured 20.|max = 18, reason = "Measured 18.|'
check pass lower-to-default 's|max = 20|max = 15|'
check fail lower-below-default 's|max = 20|max = 14|'
check fail raise 's|max = 3|max = 4|'
check fail new-row '/"b\/"/p; s|"b/", max = 3|"c/", max = 9|'
check pass remove-row '/"a\/"/d'
check fail remove-row-below-default '/"b\/"/d'
check pass remove-allow '/"Dockerfile"/,/"""/d'
check fail add-allow '/"x.rs"/p; s|"x.rs"|"z.rs"|'
check fail mixed 's|max = 20|max = 18|; /"x.rs"/p; s|"x.rs"|"z.rs"|'
check fail default 's|^max_crate_test_percent = 15|max_crate_test_percent = 20|'
check fail parse '$a\
[table]'

# protected.sh reads both copies through gh. The fake serves base for
# ref=1 and head for ref=2.
mkdir "$work/bin"
cat >"$work/bin/gh" <<EOF
#!/bin/sh
case "\$*" in *ref=1) cat "$work/base" ;; *) cat "$work/head" ;; esac
EOF
chmod +x "$work/bin/gh"
labels() {
    sed "$1" "$work/base" >"$work/head"
    (cd "$scripts/../.." && printf 'lint.toml\n' |
        PATH="$work/bin:$PATH" MERGE_BASE=1 SHA=2 GITHUB_REPOSITORY=o/r tools/scripts/protected.sh 2>/dev/null)
}
[ -z "$(labels '/"a\/"/d')" ] || {
    echo "FAIL [protected-good]: labeled a good change" >&2
    status=1
}
[ "$(labels 's|max = 3|max = 4|')" = "changes-lint-rules lint.toml" ] || {
    echo "FAIL [protected-raise]: no label" >&2
    status=1
}
exit $status
