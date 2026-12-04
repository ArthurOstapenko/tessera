#!/usr/bin/env bash
# Usage: npm-release.sh <package>
# Publishes target/publish/npm/<package> at $VERSION under the `next` tag and
# waits until the registry serves its tarball. When $PUBLISH is not true it
# does a dry run. A version npm already serves is skipped, so a rerun is safe.
# A version npm holds as staged stops the run: a maintainer must approve or
# reject it with 2FA, which a workflow token cannot do.
# Needs VERSION, PUBLISH, PUBLIC and NODE_AUTH_TOKEN.
# Set WAIT_SERVED=false to skip the registry wait after publish.
set -euo pipefail
pkg=$1
wait_served=${WAIT_SERVED:-true}
case "$wait_served" in
  true | false) ;;
  *)
    echo "::error::WAIT_SERVED must be true or false, got: $wait_served" >&2
    exit 1
    ;;
esac
dir="target/publish/npm/$pkg"
registry=https://registry.npmjs.org
tarball="$registry/$pkg/-/${pkg#*/}-$VERSION.tgz"

flags=(--access public)
if [ "$PUBLIC" = true ]; then
  flags+=(--provenance)
fi
if [ "$PUBLISH" != true ]; then
  (cd "$dir" && npm publish "${flags[@]}" --dry-run)
  exit 0
fi
flags+=(--tag next)

served() {
  curl -sfI --max-time 15 -H 'Cache-Control: no-cache' "$tarball?t=$(date +%s)" >/dev/null
}

# Prints "<stage id> <status>" for each staged entry of $pkg@$VERSION.
staged() {
  local q
  q=$(jq -rn --arg p "$pkg" '$p | @uri')
  curl -sf --max-time 15 -H "Authorization: Bearer $NODE_AUTH_TOKEN" \
    "$registry/-/stage?package=$q&page=0&perPage=100" |
    jq -r --arg v "$VERSION" '.items[] | select(.version == $v) | "\(.id) \(.status)"'
}

fail_staged() {
  echo "::error::npm holds $pkg@$VERSION as staged ($1). Run 'npm stage list $pkg', then 'npm stage approve <id>' to publish it or 'npm stage reject <id>' to let a rerun publish it again. Then rerun this job. If 'npm stage list' shows nothing, npm holds the version where no command can reach it: ask npm support to release it, or publish a new version."
  exit 1
}

check_staged() {
  local s
  if ! s=$(staged); then
    echo "::warning::could not list staged versions of $pkg"
    return 0
  fi
  if [ -n "$s" ]; then
    fail_staged "$(echo "$s" | tr '\n' ' ')"
  fi
}

if [ "$(npm view "$pkg@$VERSION" version 2>/dev/null || true)" = "$VERSION" ]; then
  echo "$pkg@$VERSION is already on npm, skipping publish"
else
  check_staged
  log=$(mktemp)
  trap 'rm -f "$log"' EXIT
  if ! (cd "$dir" && npm publish "${flags[@]}") 2>&1 | tee "$log"; then
    if grep -q 'previously staged version' "$log"; then
      fail_staged "publish refused"
    fi
    exit 1
  fi
fi

if [ "$wait_served" = false ]; then
  echo "skipping registry wait for $pkg@$VERSION (WAIT_SERVED=false)"
  exit 0
fi

# npx caches an install that ran before a platform tarball became available,
# so the launcher waits for every platform package to be served.
for i in $(seq 120); do
  if served; then
    echo "$tarball is served"
    exit 0
  fi
  if [ $((i % 8)) = 1 ]; then
    echo "waiting for $tarball, staged: $(staged 2>/dev/null | tr '\n' ' ' || echo unknown)"
  fi
  sleep 15
done
check_staged
echo "::error::$tarball not served after 30 minutes"
exit 1
