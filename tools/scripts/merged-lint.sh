#!/bin/sh
# Checks the crate that `tessera-publish --lint` writes, with the cargo
# features in $1. That crate holds every crate as a private module, so a
# `pub` item that only another crate uses shows as unused.
# An unused item fails the check when its source file is in the change
# that MERGED_LINT_DIFF names, as arguments to `git diff --name-only`
# (for example `HEAD^1 HEAD` or `--cached`). Other unused items are
# advisory: the script prints them and adds them to the job summary.
# Without MERGED_LINT_DIFF, all unused items are advisory.
# Errors and all other warnings fail the check.
set -eu
cd "$(git rev-parse --show-toplevel)"
# Return freed jemalloc arenas immediately on Linux x86_64 rustc.
export _RJEM_MALLOC_CONF="${_RJEM_MALLOC_CONF:-dirty_decay_ms:0,muzzy_decay_ms:0}"

advisory='["dead_code","unused_imports","unused_macros","unused_macro_rules"]'
crate=target/publish-lint/tessera-lint
manifest=target/publish-lint/Cargo.toml
base_feat=${1:-}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

: >"$tmp/changed"
if [ -n "${MERGED_LINT_DIFF:-}" ]; then
    # shellcheck disable=SC2086 # word splitting gives the git arguments
    git diff --name-only $MERGED_LINT_DIFF >"$tmp/changed"
fi

status=0
shard_count=0
if [ -f "$crate/shards.tsv" ]; then
    shard_count=$(wc -l <"$crate/shards.tsv" | tr -d ' ')
fi

if [ "$shard_count" -gt 1 ]; then
    : >"$tmp/other.json"
    if grep -q ',' "$manifest"; then
        cargo check --manifest-path "$manifest" \
            --workspace --exclude tessera-lint --tests \
            --message-format=json >"$tmp/other.json" || status=$?
    fi
    : >"$tmp/shards.ndjson"
    while IFS="$(printf '\t')" read -r sbin tfeat; do
        [ -n "$sbin" ] || continue
        sfeat=$base_feat
        if [ -n "$tfeat" ]; then
            sfeat=${sfeat:+$sfeat,}$tfeat
        fi
        cargo check --manifest-path "$manifest" \
            -p tessera-lint --bin "$sbin" --profile test \
            ${sfeat:+--features "$sfeat"} \
            --message-format=json >"$tmp/s_$sbin.json" || status=$?
        rmeta=$(jq -r --arg b "$sbin" \
            'select(.reason == "compiler-artifact" and .target.name == $b)
             | .filenames[] | select(endswith(".rmeta"))' \
            "$tmp/s_$sbin.json" | head -n 1)
        : >"$tmp/f_$sbin.txt"
        if [ -n "$rmeta" ]; then
            ddir=$(dirname "$rmeta")
            dbase=$(basename "$rmeta" .rmeta)
            dbase=${dbase#lib}
            if [ -f "$ddir/$dbase.d" ]; then
                tr '[:blank:]' '\n' <"$ddir/$dbase.d" | grep '\.rs$' >"$tmp/f_$sbin.txt" || true
            fi
        fi
        jq -cs --arg shard "$sbin" \
            --rawfile map "$crate/sources.tsv" \
            --rawfile files "$tmp/f_$sbin.txt" '
            ($map | split("\n") | map(select(. != "") | split("\t"))) as $map
            | def source:
                . as $f
                | ([$f | capture("(?<p>src/merged/.*)").p] | first) as $p
                | ([$map[] | select(. as $m | $p != null and ($p | startswith($m[0])))] | first) as $m
                | if $m == null then $f else $m[1] + ($p | ltrimstr($m[0])) end;
            {
                shard: $shard,
                files: ($files | split("\n") | map(select(. != "") | {(source): true}) | add // {}),
                messages: [.[] | select(.reason == "compiler-message") | .message]
            }
        ' "$tmp/s_$sbin.json" >>"$tmp/shards.ndjson"
    done <"$crate/shards.tsv"

    # Intersect advisory spans across every shard compiling their file.
    jq -cn --argjson adv "$advisory" \
        --rawfile map "$crate/sources.tsv" \
        --rawfile changed "$tmp/changed" \
        --slurpfile shards "$tmp/shards.ndjson" \
        --slurpfile other "$tmp/other.json" '
        ($map | split("\n") | map(select(. != "") | split("\t"))) as $map
        | ($changed | split("\n") | map(select(. != "") | {(.): true}) | add // {}) as $changed
        | def source:
            . as $f
            | ($f | index("src/merged/")) as $idx
            | if $idx == null then $f
              else ($f[$idx:]) as $p
              | ([$map[] | select(. as $m | $p | startswith($m[0]))] | first) as $m
              | if $m == null then $f else $m[1] + ($p | ltrimstr($m[0])) end
              end;
        def spkey($code; $sp):
            "\($code)\t\($sp.file_name | source)\t\($sp.line_start)\t\($sp.column_start)";
        def is_adv:
            (.level == "warning") and ((.code.code // "") | IN($adv[]));
        def fmt_msg:
            ([.spans[] | select(.is_primary)] | first) as $span
            | (if $span == null then null else ($span.file_name | source) end) as $src
            | {
                advisory: (is_adv and (($changed[$src // ""] // false) | not)),
                rendered: .rendered,
                out: ((if $src == null then "" else "source: \($src):\($span.line_start)\n" end) + .rendered)
              };
        ($shards | map(
            . as $s
            | {
                files: $s.files,
                warn: (
                    [$s.messages[] | select(is_adv)
                     | (.code.code // "") as $code
                     | ([.spans[] | select(.is_primary)]) as $prim
                     | ([.spans[] | select((.is_primary | not) and (.label != null))
                         | spkey($code; .)]) as $parents
                     | . as $msg
                     | $prim[]
                     | {
                         key: spkey($code; .),
                         value: {
                             src: (.file_name | source),
                             nprim: ($prim | length),
                             parents: $parents,
                             msg: $msg
                         }
                       }
                    ] | from_entries
                )
              }
        )) as $sw
        | ([$sw[].warn | keys[]] | unique) as $all_keys
        | [
            ($other[] | select(.reason == "compiler-message") | .message | fmt_msg),
            ($shards[].messages[] | select(is_adv | not) | fmt_msg),
            ($all_keys[] as $k
             | ([$sw[].warn[$k] | select(. != null)]) as $hits
             | ($hits[0].src) as $src
             | ([$sw[] | select(.files[$src] == true)]) as $owners
             | select(($owners | length) > 0)
             | ([$hits[].parents[]] | unique) as $parents
             | select(all($owners[]; . as $o | ($o.warn[$k] != null) or any($parents[]; $o.warn[.] != null)))
             | ($hits | min_by(.nprim).msg | fmt_msg)
            )
          ]
        | unique_by(.rendered) | .[]
    ' >"$tmp/classified.ndjson"
    jq -r 'select(.advisory == true) | .out' "$tmp/classified.ndjson" >"$tmp/advisory"
    jq -r 'select(.advisory == false) | .out' "$tmp/classified.ndjson" >"$tmp/blocking"
else
    set -- --manifest-path "$manifest" --workspace --tests ${base_feat:+--features "$base_feat"}
    cargo check "$@" --message-format=json >"$tmp/json" || status=$?

    # Prints messages without test duplicates matching advisory flag $1.
    pick() {
        jq -rs --argjson adv "$advisory" --argjson want "$1" \
            --rawfile map "$crate/sources.tsv" --rawfile changed "$tmp/changed" '
            ($map | split("\n") | map(select(. != "") | split("\t"))) as $map
            | ($changed | split("\n") | map(select(. != "") | {(.): true}) | add // {}) as $changed
            | def source:
                . as $f
                | ([$f | capture("(?<p>src/merged/.*)").p] | first) as $p
                | ([$map[] | select(. as $m | $p != null and ($p | startswith($m[0])))] | first) as $m
                | if $m == null then $f else $m[1] + ($p | ltrimstr($m[0])) end;
            [.[] | select(.reason == "compiler-message") | .message]
            | unique_by(.rendered) | .[]
            | ([.spans[] | select(.is_primary)] | first) as $span
            | (if $span == null then null else ($span.file_name | source) end) as $src
            | ((.level == "warning")
                and ((.code.code // "") | IN($adv[]))
                and (($changed[$src // ""] // false) | not)) as $advisory
            | select($advisory == $want)
            | (if $src == null then "" else "source: \($src):\($span.line_start)\n" end) + .rendered
            ' "$tmp/json"
    }
    pick true >"$tmp/advisory"
    pick false >"$tmp/blocking"
fi

n=$(grep -c '^source: ' "$tmp/advisory" || true)
if [ "$n" -gt 0 ]; then
    echo "::group::merged-lint: $n unused items outside this change (advisory)"
    cat "$tmp/advisory"
    echo "::endgroup::"
    echo "::warning title=merged-lint::$n unused items outside this change (advisory). The job summary lists them."
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            printf '### merged-lint: %s unused items outside this change (advisory)\n\n' "$n"
            printf '<details><summary>Warnings</summary>\n\n```text\n'
            cat "$tmp/advisory"
            printf '```\n\n</details>\n'
        } >>"$GITHUB_STEP_SUMMARY"
    fi
fi
cat "$tmp/blocking" >&2
[ "$status" = 0 ] || exit "$status"
if [ -s "$tmp/blocking" ]; then
    echo "merged-lint: these warnings fail the check: unused items in changed files, and all other warnings" >&2
    exit 1
fi
