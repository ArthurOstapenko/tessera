#!/bin/sh
# Prints "<label> <path>" for each path on stdin that needs a human
# review. The label names the kind of change: rules and checkers, CI,
# hooks and scripts, the CLI surface, the toolchain, or markdown.
# lint.toml and *allow.toml get a label unless lint-ratchet.sh finds
# only stricter changes between MERGE_BASE and SHA, read from GitHub.
# Without MERGE_BASE, SHA and GITHUB_REPOSITORY, each change gets one.
stricter() {
    for ref in "${MERGE_BASE:-}" "${SHA:-}"; do
        case "$ref" in "" | *[!0-9a-f]*) return 1 ;; esac
    done
    case "$1" in
    .github/* | .githooks/* | tools/scripts/* | *[!A-Za-z0-9._/-]* | *..* | /*) return 1 ;;
    esac
    dir=$(mktemp -d) || return 1
    ok=1
    if fetch "$MERGE_BASE" "$1" >"$dir/base" && fetch "$SHA" "$1" >"$dir/head" &&
        tools/scripts/lint-ratchet.sh "$dir/base" "$dir/head"; then
        ok=0
    fi
    rm -rf "$dir"
    return $ok
}
fetch() {
    gh api -H 'Accept: application/vnd.github.raw' \
        "repos/$GITHUB_REPOSITORY/contents/$2?ref=$1" </dev/null
}
while IFS= read -r path; do
    case "$path" in
    lint.toml | *allow.toml)
        stricter "$path" && continue
        label=changes-lint-rules
        ;;
    stickler/* | clippy.toml | */clippy.toml | rustfmt.toml | \
        */rustfmt.toml) label=changes-lint-rules ;;
    .github/* | .githooks/* | tools/scripts/*) label=changes-ci ;;
    fixtures/*) label=changes-fixtures ;;
    frontend/cli/cli.json) label=changes-cli-surface ;;
    rust-toolchain*) label=changes-toolchain ;;
    *.md) label=changes-docs ;;
    *) continue ;;
    esac
    echo "$label $path"
done
