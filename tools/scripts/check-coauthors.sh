#!/bin/sh
# Fails on Co-Authored-By trailers that credit an AI tool or bot.
# A bot has a known name, or an unread address.
# Usage: check-coauthors.sh <rev-range>
#        check-coauthors.sh --message <file>
set -e

bots='anthropic|claude|openai|chatgpt|codex|z\.ai|zhipu|glm|copilot|gemini|cursor|devin|aider|\[bot\]'
unread='<(no-?reply|bot)@|\.(invalid|example|test|localhost)>'
pattern="^[[:space:]]*co-authored-by:.*($bots|$unread)"
# The project's own apps: release-please, and the queue bot.
# GitHub credits the queue bot for merging main into a branch.
release='kindling-release-bot\[bot\][[:space:]]*<360750344\+kindling-release-bot\[bot\]'
queue='tessera-tiers\[bot\][[:space:]]*<362024860\+tessera-tiers\[bot\]'
own="^[[:space:]]*co-authored-by:[[:space:]]*($release|$queue)@users\.noreply\.github\.com>[[:space:]]*\$"

# Prints offending lines from stdin. True if any.
offending() {
    grep -v '^#' | grep -Eiv "$own" | grep -Ei "$pattern"
}

if [ "$1" = "--message" ]; then
    if offending <"$2"; then
        echo "Remove Co-Authored-By lines that credit AI tools." >&2
        exit 1
    fi
    exit 0
fi

if [ -z "$1" ]; then
    echo "usage: $0 <rev-range> | --message <file>" >&2
    exit 2
fi

failed=0
for c in $(git rev-list "$1"); do
    lines=$(git log -1 --format=%B "$c" | offending) || continue
    git log -1 --format='%h %s' "$c" >&2
    echo "$lines" | sed 's/^/    /' >&2
    failed=1
done
if [ "$failed" = 1 ]; then
    echo "Remove Co-Authored-By lines that credit AI tools." >&2
fi
exit "$failed"
