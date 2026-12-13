#!/bin/sh
# Updates frontend/recipe/catalog.json from the published model catalog.
# Keeps the file mtime intact when the downloaded bytes match.
# Fails when the download fails or the file is not a catalog.
# Families not yet published live in frontend/recipe/catalog-local.json.
set -eu
url=${CATALOG_URL:-https://github.com/kindlingai/tessera-models/releases/latest/download/catalog.json}
cd "$(git rev-parse --show-toplevel)"
dst=frontend/recipe/catalog.json
tmp=$(mktemp "${dst}.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 --max-time 60 "$url" -o "$tmp"
"${PYTHON:-python3}" -c 'import json,sys; assert json.load(open(sys.argv[1]))["families"]' "$tmp"
if [ -f "$dst" ] && cmp -s "$tmp" "$dst"; then
    rm -f "$tmp"
    exit 0
fi
chmod 644 "$tmp"
mv -f "$tmp" "$dst"
