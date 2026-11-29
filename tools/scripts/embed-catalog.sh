#!/bin/sh
# Replaces frontend/recipe/catalog.json with the published model catalog.
# It fails when the download fails or the file is not a catalog.
set -eu
url=https://github.com/kindlingai/tessera-models/releases/latest/download/catalog.json
cd "$(git rev-parse --show-toplevel)"
tmp=$(mktemp)
curl -fsSL --retry 3 --max-time 60 "$url" -o "$tmp"
python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["families"]' "$tmp"
mv "$tmp" frontend/recipe/catalog.json
