#!/bin/sh
# Runs pull request checks on pull_request_target (and reruns CI's
# success job on label or metadata edits), or posts the stickler PR
# comment and size-review labels on workflow_run.
# Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_SERVER_URL, CI_SHA,
# CHECKS_DIR and REVIEW_FILE.
# Optional: PR_NUMBER, PR_ACTION, POST_COMMENT.
set -eu

repo="repos/$GITHUB_REPOSITORY"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

pr="${PR_NUMBER:-}"
pr_action="${PR_ACTION:-}"
post_comment="${POST_COMMENT:-false}"

if [ -z "$pr" ]; then
    echo "No open PR at $CI_SHA."
    exit 0
fi

# Verify the PR is still open, non-draft, and at CI_SHA before acting.
pr_state=$(gh api "$repo/pulls/$pr" --jq '[.state, (.draft | tostring), .head.sha] | join(" ")')
read -r state draft head_sha <<EOF
$pr_state
EOF
if [ "$state" != open ] || [ "$draft" = true ] || [ "$head_sha" != "$CI_SHA" ]; then
    echo "PR #$pr is not open and ready at $CI_SHA (state=$state draft=$draft head=$head_sha)."
    exit 0
fi

if [ "$post_comment" = true ]; then
    status=0
    set -- "$CHECKS_DIR"/*.json
    if [ -e "$1" ]; then
        if stickler render "$@" --markdown "$tmp/checks.md" \
            "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/blob/$CI_SHA"; then
            PR="$pr" tools/scripts/pr-comment.sh "$tmp/checks.md" || status=1
        else
            echo "Could not render check reports."
            status=1
        fi
    fi
    if [ -f "$REVIEW_FILE" ]; then
        tr ' \t' '\n\n' <"$REVIEW_FILE" |
            grep -Ex 'lint-(file-lines|crate-files|crate-lines)' |
            sort -u >"$tmp/review" || true
        if [ -s "$tmp/review" ]; then
            PR="$pr" tools/scripts/protected-label.sh <"$tmp/review" || status=1
        fi
    fi
    exit "$status"
fi

label_files=false
case "$pr_action" in
opened | reopened | synchronize | ready_for_review)
    label_files=true
    ;;
esac

status=0
PR="$pr" SHA="$CI_SHA" LABEL_FILES="$label_files" REVIEW="" tools/scripts/pr-checks.sh || status=$?

# A finished CI success job read the old title, body, label or setting.
case "$pr_action" in
edited | labeled | unlabeled)
    tools/scripts/rerun-success.sh "$CI_SHA" || status=1
    ;;
esac

exit "$status"
