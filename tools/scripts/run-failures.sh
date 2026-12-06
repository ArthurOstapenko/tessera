#!/bin/sh
# Prints clean Markdown summaries for each job in GITHUB_RUN_ID that
# has a failed step: job link, failed step names, failure annotations,
# and matching error lines from the job log. A merge group cancels the
# run when a job fails, so the failed job shows as cancelled and only
# its steps tell it apart.
# Outside a push run, marks each failed job and failed test that also
# fails in the newest completed push run on main where that job ran.
# Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID and GITHUB_JOB.
# Optional: TITLE_FILE to record the first failing job and step title.
set -eu

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

repo="repos/$GITHUB_REPOSITORY"
esc=$(printf '\033')
tab=$(printf '\t')

gh_api() {
    tools/scripts/gh-retry.sh core gh api "$@" </dev/null 2>/dev/null
}

# Prints the job log without timestamps and ANSI escapes.
# Use curl instead of gh api because cargo color logs contain ANSI escapes.
job_log() {
    curl -sfL --max-time 30 \
        -H "Authorization: Bearer $GH_TOKEN" \
        -H "Accept: application/vnd.github+json" \
        "https://api.github.com/$repo/actions/jobs/$1/logs" 2>/dev/null |
        sed -e 's/^[0-9TZ:.-]* //' -e "s/${esc}\[[0-9;]*m//g"
}

# Prints the sorted nextest IDs of the failed tests in a job log.
failed_tests() {
    sed -nE 's/^ *(FAIL|TIMEOUT|SIG[A-Z]+) +\[[^]]*\] +(\([^)]*\) +)?//p' "$1" | sort -u
}

# Writes name, state, job ID, short SHA and run URL to main_jobs for
# each failed job, from the newest main run at or before the main this
# run tested. The newest later main run's state, short SHA and URL
# follow when one exists. Jobs that main skips or does not run are
# left out.
compare_main() {
    run=$(gh_api "$repo/actions/runs/$GITHUB_RUN_ID" \
        --jq '[.event, .workflow_id, .created_at, .updated_at] | @tsv') || return 1
    IFS="$tab" read -r event workflow created updated <<EOF
$run
EOF
    [ "$event" != push ] || return 0
    gh_api -X GET "$repo/actions/workflows/$workflow/runs" -f branch=main -f event=push \
        -f status=completed -f created="<=$updated" -f per_page=100 \
        --jq '.workflow_runs[] | [.id, .head_sha[:9], .html_url, .created_at] | @tsv' >"$tmp/main_runs" ||
        return 1
    cut -f4 "$tmp/failed_jobs" | sort -u >"$tmp/want"
    : >"$tmp/later"
    while IFS="$tab" read -r run_id sha url run_created; do
        [ -s "$tmp/want" ] || break
        gh_api --paginate "$repo/actions/runs/$run_id/jobs?per_page=100" \
            --jq '.jobs[] | [.name, (if .conclusion == "success" then "pass"
                    elif .conclusion == "failure" or any(.steps[]?; .conclusion == "failure") then "fail"
                    elif .conclusion == "skipped" then "skipped"
                    else "none" end), .id] | @tsv' \
            >"$tmp/run_jobs" || return 1
        # Skip a run that a newer push replaced before its jobs started.
        [ -s "$tmp/run_jobs" ] || continue
        : >"$tmp/left"
        : >"$tmp/later_new"
        # A push runs only the "all" leg of a matrix job, so "x (y)" falls
        # back to "x (all)".
        awk -F "$tab" -v OFS="$tab" -v sha="$sha" -v url="$url" -v left="$tmp/left" \
            -v later_new="$tmp/later_new" -v newer="$run_created" -v created="$created" '
            FILENAME == ARGV[1] { want[$1] = 1; next }
            FILENAME == ARGV[2] { later[$1] = $2 OFS $3 OFS $4; next }
            { state[$1] = $2; id[$1] = $3 }
            END {
                for (name in want) {
                    key = name
                    if (!(key in state)) sub(/ \(.*\)$/, " (all)", key)
                    if (!(key in state) || state[key] == "skipped") continue
                    s = state[key]
                    if (s == "none") {
                        print name >left
                    } else if (newer > created) {
                        if (!(name in later)) print name, s, sha, url >later_new
                        print name >left
                    } else {
                        print name, s, id[key], sha, url, later[name]
                    }
                }
            }
        ' "$tmp/want" "$tmp/later" "$tmp/run_jobs" >>"$tmp/main_jobs"
        cat "$tmp/later_new" >>"$tmp/later"
        mv "$tmp/left" "$tmp/want"
    done <"$tmp/main_runs"
}

gh api --paginate "$repo/actions/runs/$GITHUB_RUN_ID/jobs?per_page=100" \
    --jq '.jobs[] | select(.name != $ENV.GITHUB_JOB and any(.steps[]?; .conclusion == "failure"))
        | [.id, .html_url, "\(.name): \([.steps[] | select(.conclusion == "failure") | .name] | join(", "))", .name]
        | @tsv' >"$tmp/failed_jobs"

: >"$tmp/main_jobs"
main_note=
if [ -s "$tmp/failed_jobs" ] && ! compare_main; then
    main_note="Could not read CI runs on main to compare."
fi

wrote_title=0
while IFS="$tab" read -r id url title name; do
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

    job_log "$id" >"$tmp/log" || :
    grep -E '^(error(\[E[0-9]+\])?:|thread .* panicked|test .* FAILED|::error::)' -A 3 "$tmp/log" |
        grep -v -e '^##\[' -e '^--$' -e '^Prepare all required actions' -e 'The operation was canceled' |
        head -n 40 >>"$tmp/lines" || true

    printf '### [%s](%s)\n\n' "$title" "$url"
    failed_tests "$tmp/log" >"$tmp/tests"
    : >"$tmp/main_tests"
    state=
    later_state=
    mark=
    main=$(awk -F "$tab" -v name="$name" '$1 == name { print; exit }' "$tmp/main_jobs")
    if [ -n "$main" ]; then
        IFS="$tab" read -r _ state main_id sha main_url later_state later_sha later_url <<EOF
$main
EOF
    fi
    if [ "$state" = fail ]; then
        job_log "$main_id" >"$tmp/main_log" || :
        failed_tests "$tmp/main_log" >"$tmp/main_tests"
        shared=$(comm -12 "$tmp/tests" "$tmp/main_tests" | wc -l)
        verb=fails
        if [ "$later_state" = pass ]; then
            verb=failed
        fi
        mark="also $verb on main"
        # Shared tests, or no tests on either side, show the same failure.
        lead="Job also"
        same=0
        if [ -s "$tmp/tests" ] && [ -s "$tmp/main_tests" ]; then
            lead=
            if [ "$shared" -gt 0 ]; then
                lead=Also
                same=1
            fi
        elif [ ! -s "$tmp/tests" ] && [ ! -s "$tmp/main_tests" ]; then
            same=1
        fi
        if [ -n "$lead" ]; then
            printf '%s %s on main at %s ([run](%s))' "$lead" "$verb" "$sha" "$main_url"
            if [ "$same" -eq 1 ] && [ "$later_state" = pass ]; then
                printf ' and passes at %s ([run](%s)). Rebase on main.\n\n' "$later_sha" "$later_url"
            else
                printf '.\n\n'
            fi
        fi
    fi

    if [ -s "$tmp/lines" ]; then
        printf '```\n'
        cat "$tmp/lines"
        printf '```\n\n'
    else
        printf 'No error lines extracted. Open the job log for details.\n\n'
    fi

    if [ -s "$tmp/tests" ]; then
        printf 'Failed tests:\n\n'
        awk -v mark="$mark" 'FILENAME == ARGV[1] { main[$0] = 1; next }
            { print "- `" $0 "`" ($0 in main ? " (" mark ")" : "") }' "$tmp/main_tests" "$tmp/tests"
        printf '\n'
    fi
done <"$tmp/failed_jobs"

if [ -n "$main_note" ]; then
    printf '%s\n\n' "$main_note"
fi
