#!/bin/sh
# Prints the head SHA of each open PR whose tier gate result can change
# when the ranks change. A PR conflicts with a ranked PR only in a file
# both change, so these PRs are listed:
#  - each PR whose success check failed in the tier gate step. A rank
#    change can make it pass. A failure in an earlier step does not
#    depend on the ranks, and each rerun uses one of the 50 attempts
#    GitHub allows a run.
#  - each PR that changes a file that another ranked PR or a given PR
#    changes
#  - each given PR that is open
# Landing PRs do not block each other, so a file that two landing PRs
# change lists neither.
# A PR with more files than one page counts as one that changes every
# file.
# Usage: tier-affected.sh <tier-ranks.sh output> [<pr number>...]
# Needs GH_TOKEN, GITHUB_REPOSITORY and MAIN.
set -e
ranks=$1
shift
retry=tools/scripts/gh-retry.sh
tmp=$(mktemp -d)

awk '$1 != "exempt" { print $3 }' "$ranks" | jq -R 'tonumber' | jq -s . >"$tmp/ranked"
awk '$7 == "landing" { print $3 }' "$ranks" | jq -R 'tonumber' | jq -s . >"$tmp/landing"
printf '%s\n' "$@" | jq -R 'select(. != "") | tonumber' | jq -s . >"$tmp/given"

$retry graphql gh api graphql --paginate -F owner="${GITHUB_REPOSITORY%/*}" \
    -F name="${GITHUB_REPOSITORY#*/}" -F base="${MAIN#refs/heads/}" -f query='
query($owner: String!, $name: String!, $base: String!, $endCursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, baseRefName: $base, first: 50, after: $endCursor) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number headRefOid
        files(first: 100) { pageInfo { hasNextPage } nodes { path } }
        commits(last: 1) { nodes { commit { statusCheckRollup { contexts(first: 100) { nodes {
          ... on CheckRun { name conclusion databaseId }
        } } } } } }
      }
    }
  }
}' >"$tmp/prs"
jq -s '[.[].data.repository.pullRequests.nodes[] | {
    number, head: .headRefOid,
    every: .files.pageInfo.hasNextPage,
    files: [.files.nodes[].path],
    failed: (first(.commits.nodes[].commit.statusCheckRollup.contexts.nodes[]?
        | select(.name == "success" and .conclusion == "FAILURE") | .databaseId) // null)
}]' "$tmp/prs" >"$tmp/open"

# The PRs whose failed success job failed in the tier gate step.
jq -r '.[] | select(.failed != null) | "\(.number) \(.failed)"' "$tmp/open" >"$tmp/failed"
: >"$tmp/gated"
while read -r n job; do
    $retry core gh api "repos/$GITHUB_REPOSITORY/actions/jobs/$job" \
        --jq '.steps[] | select(.name | contains("tier-gate")) | .conclusion' >"$tmp/step"
    if grep -qx failure "$tmp/step"; then
        echo "$n" >>"$tmp/gated"
    fi
done <"$tmp/failed"
jq -R 'tonumber' "$tmp/gated" | jq -s . >"$tmp/gated.json"

# A given PR that has closed is not in the open list. Read its files.
echo '[]' >"$tmp/closed"
for n in "$@"; do
    if jq -e --argjson n "$n" 'any(.[]; .number == $n)' "$tmp/open" >/dev/null; then
        continue
    fi
    $retry core gh api --paginate "repos/$GITHUB_REPOSITORY/pulls/$n/files?per_page=100" \
        --jq '.[].filename' | jq -R . | jq -s --argjson n "$n" '[{number: $n, every: false, files: .}]' \
        >"$tmp/one"
    jq -s add "$tmp/closed" "$tmp/one" >"$tmp/next"
    mv "$tmp/next" "$tmp/closed"
done

jq -r --slurpfile ranked "$tmp/ranked" --slurpfile given "$tmp/given" \
    --slurpfile landing "$tmp/landing" --slurpfile closed "$tmp/closed" \
    --slurpfile gated "$tmp/gated.json" '
    . as $open
    | [$open[] | select(.number | IN($ranked[0][], $given[0][]))] + $closed[0]
    | . as $keys
    | $open[]
    | . as $pr
    | ($pr.number | IN($landing[0][])) as $mine
    | select((.number | IN($gated[0][], $given[0][])) or any($keys[];
        .number != $pr.number and ($mine and (.number | IN($landing[0][])) | not) and
        (.every or $pr.every or
            any(.files[]; IN($pr.files[])))))
    | .head' "$tmp/open"
