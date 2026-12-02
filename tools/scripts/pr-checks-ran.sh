#!/bin/sh
# Fails unless the newest PR gate run on this commit passed.
# A run that GitHub blocks or skips must not let a PR through.
# Needs GH_TOKEN, SHA and GITHUB_REPOSITORY in the environment.
set -e
runs="repos/$GITHUB_REPOSITORY/actions/runs"
paths='[".github/workflows/ci-gate.yml", ".github/workflows/pr-checks.yml"]'
# Removing a hold label reruns success while the gate run is still going.
# Non-held added labels skip the job. Skipped runs do not count.
for _ in $(seq 30); do
    run=$(gh api "$runs?head_sha=$SHA&event=pull_request_target&per_page=100" \
        --jq "[.workflow_runs[] | select(.conclusion != \"skipped\" and (.path | IN(${paths}[])))][0] // empty
            | \"\\(.status) \\(.conclusion) \\(.html_url)\"")
    case "$run" in
    "completed success "*) exit 0 ;;
    completed*)
        echo "PR checks did not pass: ${run#completed }"
        exit 1
        ;;
    esac
    sleep 10
done
echo "No finished PR checks run for $SHA."
exit 1
