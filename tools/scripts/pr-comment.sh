#!/bin/sh
# Creates or edits the pull request comment a report owns.
# The report's first line is a marker that finds its comment.
# A comment that already holds the report stays as it is.
# Usage: pr-comment.sh <report.md>
# Needs GH_TOKEN, PR and GITHUB_REPOSITORY in the environment.
set -e
report=$1
[ -f "$report" ] || exit 0
marker=$(head -n 1 "$report")
comments="repos/$GITHUB_REPOSITORY/issues/$PR/comments"
tmp=$(mktemp -d)
gh api --paginate "$comments" \
    --jq ".[] | select(.body | startswith(\"$marker\")) | {id, body}" |
    jq -s '.[0] // empty' >"$tmp/found"
if [ -s "$tmp/found" ]; then
    # GitHub may store the body with CRLF line ends or without the last
    # newline, so compare the text without them.
    jq -r .body "$tmp/found" | tr -d '\r' >"$tmp/old"
    tr -d '\r' <"$report" >"$tmp/new"
    if [ "$(cat "$tmp/old")" = "$(cat "$tmp/new")" ]; then
        exit 0
    fi
    id=$(jq -r .id "$tmp/found")
    gh api -X PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$id" -F body=@"$report" >/dev/null
elif ! grep -q '^None found' "$report"; then
    # A clean run without an earlier comment posts nothing.
    gh api "$comments" -F body=@"$report" >/dev/null
fi
