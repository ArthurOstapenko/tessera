#!/bin/sh
# Prints the comma-separated IDs of the newest artifact for each name
# that matches a jq regex in a workflow run. A job that reruns uploads
# its artifact again under the same name, and the run then lists both
# copies. A job that did not rerun keeps the copy from its own attempt.
# Usage: latest-artifacts.sh <run_id> <name_regex>
# Needs GH_TOKEN and GITHUB_REPOSITORY.
set -eu
tab=$(printf '\t')
gh api --paginate "repos/$GITHUB_REPOSITORY/actions/runs/$1/artifacts?per_page=100" \
    --jq ".artifacts[] | select(.expired | not) | select(.name | test(\"$2\"))
        | [.name, .created_at, .id] | @tsv" |
    sort -t "$tab" -k1,1 -k2,2r |
    awk -F '\t' '$1 != last { ids = ids sep $3; sep = ","; last = $1 } END { print ids }'
