#!/bin/sh
# Checks the crate that `tessera-publish --lint` writes, with the cargo
# features in $1. That crate holds every crate as a private module, so a
# `pub` item that only another crate uses shows as unused.
# An unused item fails the check when its source file is in the change
# that MERGED_LINT_DIFF names, as arguments to `git diff --name-only`
# (for example `HEAD^1 HEAD` or `--cached`). Other unused items are
# advisory: the script prints them and adds them to the job summary.
# Without MERGED_LINT_DIFF, all unused items are advisory.
# Errors and all other warnings fail the check.
set -eu
cd "$(git rev-parse --show-toplevel)"
advisory='["dead_code","unused_imports","unused_macros","unused_macro_rules"]'
crate=target/publish-lint/tessera-lint
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

: >"$tmp/changed"
if [ -n "${MERGED_LINT_DIFF:-}" ]; then
    # shellcheck disable=SC2086 # word splitting gives the git arguments
    git diff --name-only $MERGED_LINT_DIFF >"$tmp/changed"
fi

set -- --manifest-path target/publish-lint/Cargo.toml --workspace --tests ${1:+--features "$1"}
status=0
cargo check "$@" --message-format=json >"$tmp/json" || status=$?

# Prints the messages, without the copies from the test build, that are
# advisory ($want true) or not ($want false). Each starts with the
# source path of its primary span.
pick() {
    jq -rs --argjson adv "$advisory" --argjson want "$1" \
        --rawfile map "$crate/sources.tsv" --rawfile changed "$tmp/changed" '
        ($map | split("\n") | map(select(. != "") | split("\t"))) as $map
        | ($changed | split("\n") | map(select(. != "") | {(.): true}) | add // {}) as $changed
        | def source:
            . as $f
            | ([$f | capture("(?<p>src/merged/.*)").p] | first) as $p
            | ([$map[] | select(. as $m | $p != null and ($p | startswith($m[0])))] | first) as $m
            | if $m == null then $f else $m[1] + ($p | ltrimstr($m[0])) end;
        [.[] | select(.reason == "compiler-message") | .message]
        | unique_by(.rendered) | .[]
        | ([.spans[] | select(.is_primary)] | first) as $span
        | (if $span == null then null else ($span.file_name | source) end) as $src
        | ((.level == "warning")
            and ((.code.code // "") | IN($adv[]))
            and (($changed[$src // ""] // false) | not)) as $advisory
        | select($advisory == $want)
        | (if $src == null then "" else "source: \($src):\($span.line_start)\n" end) + .rendered
        ' "$tmp/json"
}
pick true >"$tmp/advisory"
pick false >"$tmp/blocking"

n=$(grep -c '^source: ' "$tmp/advisory" || true)
if [ "$n" -gt 0 ]; then
    echo "::group::merged-lint: $n unused items outside this change (advisory)"
    cat "$tmp/advisory"
    echo "::endgroup::"
    echo "::warning title=merged-lint::$n unused items outside this change (advisory). The job summary lists them."
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            printf '### merged-lint: %s unused items outside this change (advisory)\n\n' "$n"
            printf '<details><summary>Warnings</summary>\n\n```text\n'
            cat "$tmp/advisory"
            printf '```\n\n</details>\n'
        } >>"$GITHUB_STEP_SUMMARY"
    fi
fi
cat "$tmp/blocking" >&2
[ "$status" = 0 ] || exit "$status"
if [ -s "$tmp/blocking" ]; then
    echo "merged-lint: these warnings fail the check: unused items in changed files, and all other warnings" >&2
    exit 1
fi
