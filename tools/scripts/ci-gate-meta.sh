#!/bin/sh
# Prints key=value outputs for ci-gate.yml on stdout.
# Resolves the pull request and CI run for workflow_run,
# pull_request_target, and workflow_dispatch triggers.
# Needs GH_TOKEN, GITHUB_REPOSITORY and EVENT_NAME.
set -eu

repo="repos/$GITHUB_REPOSITORY"
ci_run_id=''
sha=''
pr=''
pr_action=''
post_comment=false

# commits/<sha>/pulls returns empty for open fork PRs, so query pulls by head first.
find_open_pr() {
    head_owner=$1
    head_branch=$2
    head_sha=$3
    found=''
    if [ -n "$head_owner" ] && [ "$head_owner" != - ] &&
        [ -n "$head_branch" ] && [ "$head_branch" != - ]; then
        found=$(gh api -X GET "$repo/pulls" -f state=open -f head="$head_owner:$head_branch" \
            --jq "[.[] | select(.head.sha == \"$head_sha\")][0].number // empty")
    fi
    if [ -z "$found" ]; then
        found=$(gh api "$repo/commits/$head_sha/pulls" \
            --jq "[.[] | select(.state == \"open\" and .head.sha == \"$head_sha\")][0].number // empty")
    fi
    printf '%s' "$found"
}

case "$EVENT_NAME" in
workflow_dispatch)
    info=$(gh api "$repo/actions/runs/$INPUT_RUN_ID" \
        --jq '[.id, .event, .head_sha, (.head_repository.owner.login // "-"), (.head_branch // "-")] | @tsv')
    IFS=$(printf '\t') read -r ci_run_id ci_event sha wr_owner wr_branch <<EOF
$info
EOF
    pr_action=workflow_dispatch
    if [ "$ci_event" = pull_request ]; then
        pr=$(find_open_pr "$wr_owner" "$wr_branch" "$sha")
        [ -z "$pr" ] || post_comment=true
    fi
    ;;
workflow_run)
    ci_run_id=$WR_ID
    sha=$WR_SHA
    pr_action=workflow_run
    if [ "$WR_EVENT" = pull_request ]; then
        pr=$(find_open_pr "${WR_HEAD_OWNER:-}" "${WR_HEAD_BRANCH:-}" "$sha")
        [ -z "$pr" ] || post_comment=true
    fi
    ;;
pull_request_target)
    pr=$PR_NUMBER
    pr_action=$PR_ACTION
    sha=$PR_SHA
    ;;
*)
    echo "Unsupported event: $EVENT_NAME" >&2
    exit 1
    ;;
esac

printf 'ci_run_id=%s\nsha=%s\npr=%s\npr_action=%s\npost_comment=%s\n' \
    "$ci_run_id" "$sha" "$pr" "$pr_action" "$post_comment"
