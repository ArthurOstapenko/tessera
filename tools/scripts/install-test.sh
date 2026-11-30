#!/bin/sh
# Runs tools/publish/install.sh against a release made of local files.
# Needs curl, because the releases are file:// URLs.
set -eu

script=$(cd "$(dirname "$0")/../publish" && pwd)/install.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# release <dir> <text>: a release whose binaries print <text>.
release() {
    mkdir -p "$1"
    for p in linux-x64 linux-arm64 darwin-arm64; do
        printf '#!/bin/sh\necho %s\n' "$2" > "$1/tesserax-$p"
    done
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$1" && sha256sum tesserax-* > SHA256SUMS)
    else
        (cd "$1" && shasum -a 256 tesserax-* > SHA256SUMS)
    fi
}

# run <dir> [NAME=value]...: runs the script with a clean HOME.
run() {
    dir=$1
    shift
    env HOME="$work/home" TESSERA_RELEASES="file://$work/releases" \
        TESSERA_INSTALL_DIR="$dir" "$@" sh "$script"
}

release "$work/releases/latest/download" latest
release "$work/releases/download/v1.2.3" pinned
release "$work/releases/download/v6.6.6" damaged
echo changed >> "$work/releases/download/v6.6.6/tesserax-linux-x64"
echo changed >> "$work/releases/download/v6.6.6/tesserax-linux-arm64"
echo changed >> "$work/releases/download/v6.6.6/tesserax-darwin-arm64"

run "$work/a"
[ "$("$work/a/tesserax")" = latest ]
[ "$("$work/a/tessera")" = latest ]

mkdir -p "$work/d"
echo mine > "$work/d/tessera"
run "$work/d"
[ "$(cat "$work/d/tessera")" = mine ]

run "$work/b" TESSERA_VERSION=1.2.3
[ "$("$work/b/tesserax")" = pinned ]

# The API lists a draft first, and next skips it.
printf '%s' '[{"id":2,"author":{"login":"bot","id":9},"tag_name":"v6.6.6","name":"v6.6.6","draft":true,"prerelease":false,"assets":[]},{"id":1,"author":{"login":"bot","id":9},"tag_name":"v1.2.3","name":"v1.2.3","draft":false,"prerelease":true,"assets":[{"name":"SHA256SUMS","state":"uploaded"}]}]' > "$work/api.json"
run "$work/e" TESSERA_VERSION=next TESSERA_API="file://$work/api.json"
[ "$("$work/e/tesserax")" = pinned ]

if run "$work/c" TESSERA_VERSION=6.6.6; then
    echo "a wrong checksum did not stop the install" >&2
    exit 1
fi
[ -z "$(ls -A "$work/c")" ]

echo "install.sh: ok"
