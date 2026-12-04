#!/bin/sh
# Prints clean Markdown summaries for each job in GITHUB_RUN_ID that
# has a failed step: job link, failed step names, failure annotations,
# and matching error lines from the job log. A merge group cancels the
# run when a job fails, so the failed job shows as cancelled and only
# its steps tell it apart.
# Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID and GITHUB_JOB.
# Optional: TITLE_FILE to record the first failing job and step title.
set -eu

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

repo="repos/$GITHUB_REPOSITORY"
esc=$(printf '\033')
tab=$(printf '\t')

gh api --paginate "$repo/actions/runs/$GITHUB_RUN_ID/jobs?per_page=100" \
    --jq '.jobs[] | select(.name != $ENV.GITHUB_JOB and any(.steps[]?; .conclusion == "failure"))
        | [.id, .html_url, "\(.name): \([.steps[] | select(.conclusion == "failure") | .name] | join(", "))"]
        | @tsv' >"$tmp/failed_jobs"

wrote_title=0
while IFS="$tab" read -r id url title; do
    [ -n "$id" ] || continue
    if [ "$wrote_title" -eq 0 ] && [ -n "${TITLE_FILE:-}" ]; then
        printf '%s\n' "$title" >"$TITLE_FILE"
        wrote_title=1
    fi

    gh api "$repo/check-runs/$id/annotations" --jq '.[]
        | select(.annotation_level == "failure"
            and (.message | test("^(The run was canceled|The operation was canceled|Process completed with exit code)") | not)
            and (.message | contains("It cancels the run") | not))
        | "\(.path):\(.start_line): \(.message)"' >"$tmp/lines" 2>/dev/null || : >"$tmp/lines"

    # Use curl instead of gh api because cargo color logs contain ANSI escapes.
    curl -sfL --max-time 30 \
        -H "Authorization: Bearer $GH_TOKEN" \
        -H "Accept: application/vnd.github+json" \
        "https://api.github.com/$repo/actions/jobs/$id/logs" 2>/dev/null |
        sed -e 's/^[0-9TZ:.-]* //' -e "s/${esc}\[[0-9;]*m//g" |
        grep -E '^(error(\[E[0-9]+\])?:|thread .* panicked|test .* FAILED|::error::)' -A 3 |
        grep -v -e '^##\[' -e '^--$' -e '^Prepare all required actions' -e 'The operation was canceled' |
        head -n 40 >>"$tmp/lines" || true

    printf '### [%s](%s)\n\n' "$title" "$url"
    if [ -s "$tmp/lines" ]; then
        printf '```\n'
        cat "$tmp/lines"
        printf '```\n\n'
    else
        printf 'No error lines extracted. Open the job log for details.\n\n'
    fi
done <"$tmp/failed_jobs"
