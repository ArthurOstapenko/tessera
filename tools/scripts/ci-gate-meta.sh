#!/bin/sh
# Prints key=value outputs for ci-gate.yml on stdout.
# Resolves the CI run and pull request for workflow_run,
# pull_request_target, and workflow_dispatch triggers.
# Needs GH_TOKEN, GITHUB_REPOSITORY and EVENT_NAME.
set -eu

repo="repos/$GITHUB_REPOSITORY"
ci_run_id=''
ci_attempt=''
ci_event=''
sha=''
pr=''
pr_action=''
post_comment=false

case "$EVENT_NAME" in
workflow_dispatch)
    info=$(gh api "$repo/actions/runs/$INPUT_RUN_ID" \
        --jq '[.id, .run_attempt, .event, .head_sha] | @tsv')
    IFS=$(printf '\t') read -r ci_run_id ci_attempt ci_event sha <<EOF
$info
EOF
    pr_action=workflow_dispatch
    if [ "$ci_event" = pull_request ]; then
        pr=$(gh api "$repo/commits/$sha/pulls" \
            --jq "[.[] | select(.state == \"open\" and .head.sha == \"$sha\")][0].number // empty")
        [ -z "$pr" ] || post_comment=true
    fi
    ;;
workflow_run)
    ci_run_id=$WR_ID
    ci_attempt=$WR_ATTEMPT
    ci_event=$WR_EVENT
    sha=$WR_SHA
    pr_action=workflow_run
    if [ "$ci_event" = pull_request ]; then
        pr=$(gh api "$repo/commits/$sha/pulls" \
            --jq "[.[] | select(.state == \"open\" and .head.sha == \"$sha\")][0].number // empty")
        [ -z "$pr" ] || post_comment=true
    fi
    ;;
pull_request_target)
    pr=$PR_NUMBER
    pr_action=$PR_ACTION
    sha=$PR_SHA
    ci_event=pull_request
    # Only reuse a CI run if the newest non-skipped run on this commit finished.
    run_info=$(gh api "$repo/actions/workflows/ci.yml/runs?head_sha=$sha&event=pull_request&per_page=20" \
        --jq '[.workflow_runs[] | select(.conclusion != "skipped")][0]
            | select(. != null and .status == "completed")
            | "\(.id)\t\(.run_attempt)"')
    if [ -n "$run_info" ]; then
        IFS=$(printf '\t') read -r ci_run_id ci_attempt <<EOF
$run_info
EOF
    fi
    ;;
*)
    echo "Unsupported event: $EVENT_NAME" >&2
    exit 1
    ;;
esac

printf 'ci_run_id=%s\nci_attempt=%s\nci_event=%s\nsha=%s\npr=%s\npr_action=%s\npost_comment=%s\n' \
    "$ci_run_id" "$ci_attempt" "$ci_event" "$sha" "$pr" "$pr_action" "$post_comment"
