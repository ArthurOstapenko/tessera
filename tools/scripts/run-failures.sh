#!/bin/sh
# Prints, for each other job of this run with a failed step, the step
# name, its error annotations and the error lines of its log. The first
# error line also goes to an annotation on the run summary. A merge group
# cancels the run when a job fails, so the failed job shows as
# cancelled and only its steps tell it apart.
# Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID and GITHUB_JOB.
tmp=$(mktemp -d)
repo=repos/$GITHUB_REPOSITORY
gh api --paginate "$repo/actions/runs/$GITHUB_RUN_ID/jobs?per_page=100" \
    --jq '.jobs[] | select(.name != $ENV.GITHUB_JOB and any(.steps[]?; .conclusion == "failure"))
        | "\(.id) \(.name): \([.steps[] | select(.conclusion == "failure") | .name] | join(", "))"' |
    while read -r id title; do
        gh api "$repo/check-runs/$id/annotations" --jq '.[]
            | select(.annotation_level == "failure"
                and (.message | test("^(The run was canceled|Process completed with exit code)") | not))
            | "\(.path):\(.start_line): \(.message)"' >"$tmp/lines"
        gh api "$repo/actions/jobs/$id/logs" |
            sed -e 's/^[0-9TZ:.-]* //' -e 's/\x1b\[[0-9;]*m//g' |
            grep -E '^(error(\[E[0-9]+\])?:|thread .* panicked|test .* FAILED|::error::)' -A 3 |
            grep -v -e '^##\[' -e '^--$' -e '^Prepare all required actions' |
            head -n 40 >>"$tmp/lines"
        first=$(head -n 1 "$tmp/lines")
        echo "::error title=$title::${first:-No error lines found. Read the job log.}"
        sed 's/^/  /' "$tmp/lines"
    done
