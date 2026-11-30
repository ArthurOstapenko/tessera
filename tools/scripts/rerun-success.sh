#!/bin/sh
# Reruns the CI success job of each head SHA given.
# A run whose success job has not started reads the new state when
# it starts, so it is left alone. A success job that started or
# finished may have read the old state. GitHub reruns a job only in
# a finished run, so wait for the run, then rerun.
# A SHA that is no longer the head of an open PR is left alone, as the
# run of the new head reads the new state. A run with a cancelled job
# other than success is left alone too, as a rerun of its success job
# fails again on that job. Two runs can share a SHA, so a run that did
# not end cancelled is picked first.
# Needs GH_TOKEN and GITHUB_REPOSITORY.
# The SHAs do not depend on each other, and one may wait for its run,
# so each SHA runs in its own process. GitHub allows a client 100
# requests at once.
if [ $# -gt 1 ]; then
    printf '%s\n' "$@" | xargs -n 1 -P 100 "$0"
    exit
fi
tmp=$(mktemp -d)
status=0
# Reads the jobs of run $1: the count of cancelled jobs other than
# success, then the id and status of the success job.
success_job() {
    if ! gh run view -R "$GITHUB_REPOSITORY" "$1" --json jobs \
        --jq '([.jobs[] | select(.name != "success" and .conclusion == "cancelled")] | length),
            (.jobs[] | select(.name == "success") | "\(.databaseId) \(.status)")' >"$tmp/job"; then
        echo "Could not read the jobs of run $1."
        return 1
    fi
    job=
    { read -r cancelled && read -r job jobstate; } <"$tmp/job" || true
}
for sha in "$@"; do
    if ! gh run list -R "$GITHUB_REPOSITORY" --workflow ci.yml --commit "$sha" \
        --json databaseId,status,conclusion \
        --jq '(map(select(.conclusion != "cancelled")) + .)[0] // empty | "\(.databaseId) \(.status)"' >"$tmp/run"; then
        echo "Could not list the CI runs of $sha."
        status=1
        continue
    fi
    [ -s "$tmp/run" ] || continue
    read -r run state <"$tmp/run"
    if ! success_job "$run"; then
        status=1
        continue
    fi
    [ -n "$job" ] || continue
    if [ "$state" != completed ]; then
        case "$jobstate" in
        in_progress | completed) gh run watch -R "$GITHUB_REPOSITORY" "$run" >/dev/null || true ;;
        *) continue ;;
        esac
        if ! success_job "$run"; then
            status=1
            continue
        fi
    fi
    [ "$cancelled" = 0 ] || continue
    if ! gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run" \
        --jq '"\(.head_repository.owner.login):\(.head_branch)"' >"$tmp/head" ||
        ! gh api -X GET "repos/$GITHUB_REPOSITORY/pulls" -f state=open -f head="$(cat "$tmp/head")" \
            --jq ".[] | select(.head.sha == \"$sha\") | .number" >"$tmp/pr"; then
        echo "Could not list the pull requests of $sha."
        status=1
        continue
    fi
    [ -s "$tmp/pr" ] || continue
    gh run rerun -R "$GITHUB_REPOSITORY" --job "$job" || status=1
done
exit $status
