#!/bin/sh
# Fails unless the PR author is listed in CREDITS.md as "- Name (@login)"
# or "- Name (@login, X: @handle)". Lines without "- " still pass, so
# branches made before the list format do not fail.
# Reads CREDITS.md from main and from the PR head as data. The author
# must be in one of them. Each copy must have the header line, a blank
# line, then one contributor on each line.
# Needs GH_TOKEN, GITHUB_REPOSITORY, SHA, AUTHOR and AUTHOR_TYPE.
set -e
[ "$AUTHOR_TYPE" = Bot ] && exit 0
tmp=$(mktemp -d)
status=0
found=
for q in "" "?ref=$SHA"; do
    gh api -H 'Accept: application/vnd.github.raw' \
        "repos/$GITHUB_REPOSITORY/contents/CREDITS.md$q" >"$tmp/credits" 2>/dev/null || continue
    if ! awk '
        NR == 1 { if ($0 != "tessera is brought to you by the following contributors:") bad = 1; next }
        NR == 2 { if ($0 != "") bad = 1; next }
        !/^(- )?[^()@ -][^()@]* \(@[A-Za-z0-9][A-Za-z0-9-]*(, X: @[A-Za-z0-9_]+)?\)$/ { print "CREDITS.md line " NR ": " $0; bad = 1 }
        END { exit bad }' "$tmp/credits"; then
        echo "CREDITS.md${q:+ at $SHA} does not follow the format."
        status=1
    fi
    grep -qE "^(- )?[^()@]+ \(@$AUTHOR(, X: @[A-Za-z0-9_]+)?\)$" "$tmp/credits" && found=1
done
if [ -z "$found" ]; then
    echo "Add yourself to CREDITS.md as a new line in this form:"
    echo "- Your Name (@$AUTHOR)"
    echo "or, with an X handle:"
    echo "- Your Name (@$AUTHOR, X: @handle)"
    status=1
fi
exit $status
