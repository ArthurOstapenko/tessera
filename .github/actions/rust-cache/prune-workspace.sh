#!/usr/bin/env bash
# Deletes build outputs of workspace crates from a Cargo target directory so
# the saved cache holds only third-party crates.
# Usage: prune-workspace.sh <target-dir>
set -euo pipefail

target_dir="$1"
command -v jq >/dev/null || { echo "prune-workspace.sh: jq is required" >&2; exit 1; }

metadata=$(cargo metadata --no-deps --format-version 1 --offline)
packages=$(jq -r '.packages[].name' <<<"$metadata" | sort -u | paste -sd '|' -)
targets=$(jq -r '.packages[].targets[].name | gsub("-"; "_")' <<<"$metadata" | sort -u | paste -sd '|' -)

hash='-[0-9a-f]{16}'
pkg_re="/(\.fingerprint|build)/(${packages})${hash}$"
deps_re="/deps/(lib)?(${targets})${hash}(\.[a-z0-9.]+)?$"

list=$(mktemp)
trap 'rm -f "$list"' EXIT
for profile in "$target_dir/debug" "$target_dir/release" "$target_dir"/*/debug "$target_dir"/*/release; do
  [ -d "$profile" ] || continue
  for dir in .fingerprint build deps; do
    [ -d "$profile/$dir" ] || continue
    find "$profile/$dir" -mindepth 1 -maxdepth 1
  done
done | grep -E "$pkg_re|$deps_re" > "$list" || true

tr '\n' '\0' < "$list" | xargs -0 rm -rf --
echo "prune-workspace.sh: removed $(wc -l < "$list" | tr -d ' ') workspace entries"
