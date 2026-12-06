#!/bin/sh
# Fails when a `pub use` name has no user in the workspace.
# `tessera-publish --lint` makes each crate a private module, so CI
# then flags the name as `unused_imports`.
# Checks `pub use` lines the diff changes, and those of names it removes.
# A name in a file that the diff does not change only gives a warning.
# No arguments: the staged diff. Else a range, as for `git diff`.
# A use names the module, the crate or an alias of either, or reaches
# it through `super`, `self` or a glob. A glob `pub use` is a use.
set -e
cd "$(git rev-parse --show-toplevel)"
name=reexport-check
if [ $# -eq 0 ]; then
    rev=
    tree=--cached
    range=--cached
else
    case "$1" in
    *..*) range=$1 ;;
    *) range=$1..HEAD ;;
    esac
    rev=${range##*..}
    rev=${rev:-HEAD}
    tree=$rev
    for end in "${range%%..*}" "$rev"; do
        [ -z "$end" ] || git rev-parse --verify -q "$end^{commit}" >/dev/null || {
            echo "$name: \`$end\` is not a commit" >&2
            exit 1
        }
    done
fi
show() { git show "$rev:$1"; }
paths() { git grep -l "$@" "$tree" -- '*.rs' | sed "s|^$rev:||"; }
# Prints `path:line:text` for each path in the first column of file $1.
dump() {
    [ -s "$1" ] || return 0
    cut -f 1 "$1" | tr '\n' '\0' | xargs -0 git grep -n -e '' "$tree" -- | sed "s|^$rev:||"
}

# `names` prints `path<TAB>name` for each `pub use` name in the line
# ranges of the table, or in all lines for `all`.
# `uses` prints `path<TAB>name` for each table row that has a use.
scan() {
    awk -v mode="$1" -v table="$2" '
    function leaf(tok, prefix, n) {
        if (tok == "") return
        n = tok
        if (n ~ / as /) sub(/.* as /, "", n)
        else if (n == "self") { n = prefix; sub(/::$/, "", n) }
        sub(/.*::/, "", n)
        if (n ~ /^([A-Za-z_][A-Za-z0-9_]*|[*])$/ && n != "_") print path "\t" n
    }
    function names(s, i, c, tok, depth, open) {
        while ((i = index(s, "pub use ")) > 0) s = substr(s, i + 8)
        depth = 0
        open[0] = ""
        for (i = 1; i <= length(s); i++) {
            c = substr(s, i, 1)
            if (c == "{") { open[++depth] = tok; tok = "" }
            else if (c == "," || c == "}") {
                leaf(tok, open[depth])
                tok = ""
                if (c == "}") depth--
            } else tok = tok c
        }
        leaf(tok, open[depth])
    }
    function wanted(last, k, r, b, i) {
        k = split(ranges[path], r, " ")
        for (i = 1; i <= k; i++) {
            if (r[i] == "all") return 1
            split(r[i], b, "-")
            if (first <= b[2] + 0 && last >= b[1] + 0) return 1
        }
        return 0
    }
    function stmt(s, last, t, x, k, w, i, m, ts, j) {
        gsub(/[ \t]+/, " ", s)
        gsub(/ *:: */, "::", s)
        gsub(/ *[{] */, "{", s)
        gsub(/ *[}] */, "}", s)
        gsub(/ *, */, ",", s)
        if (mode == "names") {
            if (index(s, "pub use ") && wanted(last)) names(s)
            return
        }
        if (s ~ /::([*]|[{].*[*])/)
            for (t = 1; t <= nt; t++) if (s ~ glob[t]) {
                globbed[t] = 1
                if (index(s, "pub use ")) used[t] = 1
            }
        k = split(s, w, /[^A-Za-z0-9_]+/)
        for (i = 1; i <= k; i++) {
            if (!(w[i] in byname) || (w[i] in done)) continue
            done[w[i]] = 1
            m = split(byname[w[i]], ts, " ")
            for (j = 1; j <= m; j++) {
                t = ts[j]
                x = s
                if (path == tf[t]) sub(/pub use .*/, "", x)
                if (x ~ bare[t]) seen[t] = 1
                if (x ~ via[t]) used[t] = 1
            }
        }
        delete done
    }
    function finish(t) {
        if (text ~ /[^ \t]/) stmt(text, no)
        text = ""
        first = 0
        for (t = 1; t <= nt; t++) {
            if (seen[t] && (path == tf[t] || globbed[t])) used[t] = 1
            seen[t] = globbed[t] = 0
        }
    }
    function start(t, v) {
        for (t = 1; t <= nt; t++) {
            v = tvia[t]
            if (index(path, tcrate[t]) == 1 && troot[t]) v = v "|crate"
            if (index(path, tkids[t]) == 1) v = v "|super"
            via[t] = "(^|" nw ")(" macro v ")::([{](.*" nw ")?)?" tn[t] "(" nw "|$)"
            sub(/^[|]/, "", v)
            glob[t] = v == "" ? "^$" : "(^|" nw ")(" v ")::([*]|[{](.*" nw ")?[*])"
        }
    }
    BEGIN {
        FS = "\t"
        nw = "[^A-Za-z0-9_]"
        macro = "[#$][A-Za-z_][A-Za-z0-9_]*"
        while ((getline row < table) > 0) {
            split(row, c, "\t")
            if (mode == "names") { ranges[c[1]] = c[2]; continue }
            nt++
            tf[nt] = c[1]; tn[nt] = c[2]; tcrate[nt] = c[3] "/"
            tkids[nt] = c[4]; tvia[nt] = c[5]; troot[nt] = c[6]
            byname[c[2]] = byname[c[2]] " " nt
            bare[nt] = "((^|[^:A-Za-z0-9_])|self::)" c[2] "(" nw "|$)"
        }
    }
    {
        p = index($0, ":")
        file = substr($0, 1, p - 1)
        line = substr($0, p + 1)
        p = index(line, ":")
        if (file != path) {
            finish()
            path = file
            start()
        }
        no = substr(line, 1, p - 1) + 0
        line = substr(line, p + 1)
        sub(/\r$/, "", line)
        sub(/\/\/.*/, "", line)
        while ((i = index(line, ";")) > 0) {
            if (first == 0) first = no
            stmt(text " " substr(line, 1, i - 1), no)
            text = ""
            first = 0
            line = substr(line, i + 1)
        }
        if (first == 0 && line ~ /[^ \t]/) first = no
        text = text " " line
    }
    END {
        finish()
        if (mode == "uses") for (t = 1; t <= nt; t++) if (used[t]) print tf[t] "\t" tn[t]
    }'
}

# The crate directory that holds a file, or nothing.
crate_of() {
    dir=$(dirname "$1")
    while [ "$dir" != . ]; do
        if grep -qxF "$dir" "$work/crates"; then
            echo "$dir"
            return
        fi
        dir=$(dirname "$dir")
    done
}

# Writes `file<TAB>name` for each re-exported name to check.
targets() {
    git diff -U0 --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ "$range" -- '*.rs' | awk '
        { sub(/\r$/, "") }
        /^diff --git / { head = 1; next }
        head && /^\+\+\+ / { f = ($0 == "+++ /dev/null") ? "" : substr($0, 7); next }
        /^@@/ {
            head = 0
            if (f == "") next
            split($3, a, ",")
            n = (2 in a) ? a[2] : 1
            if (n > 0) print "add\t" f "\t" substr(a[1], 2) "-" substr(a[1], 2) + n - 1
            next
        }
        head { next }
        /^-/ { print "del\t" substr($0, 2) }
        /^\+/ { print "new\t" substr($0, 2) }
    ' >"$work/diff"
    awk -F '\t' '$1 == "add" { r[$2] = r[$2] " " $3 } END { for (f in r) print f "\t" r[f] }' \
        "$work/diff" >"$work/ranges"
    dump "$work/ranges" | scan names "$work/ranges"
    for kind in del new; do
        awk -F '\t' -v k="$kind" '$1 == k { print $2 }' "$work/diff" |
            tr -c 'A-Za-z0-9_' '\n' | sort -u >"$work/$kind"
    done
    comm -23 "$work/del" "$work/new" >"$work/gone"
    [ -s "$work/gone" ] || return 0
    paths -e 'pub use ' | awk '{ print $0 "\tall" }' >"$work/all"
    dump "$work/all" | scan names "$work/all" |
        awk -F '\t' -v gone="$work/gone" '
            BEGIN { while ((getline w < gone) > 0) g[w] = 1 }
            $2 in g'
}

# Writes the `uses` table rows for file $1 and the names on stdin.
rows() {
    f=$1
    rel=${f#"$crate"/}
    stem=${f##*/}
    stem=${stem%.rs}
    kids=${f%.rs}/
    case "$stem" in
    lib | main | mod) kids=${f%/*}/ ;;
    esac
    [ "$stem" = mod ] && stem=$(basename "${f%/*}")
    root=0
    case "$rel" in
    tests/*/* | examples/*/* | benches/*/* | src/bin/*/*) ;;
    src/lib.rs)
        stem=$(show "$crate/Cargo.toml" | awk -F '"' '
            /^\[/ { sect = $0 }
            /^name *=/ && sect == "[package]" { pkg = $2 }
            /^name *=/ && sect == "[lib]" { lib = $2 }
            END { n = lib ? lib : pkg; gsub(/-/, "_", n); print n }')
        root=1
        ;;
    src/main.rs | src/bin/* | tests/* | examples/*)
        stem=
        root=1
        ;;
    benches/* | build.rs) stem= ;;
    esac
    inline=$(show "$f" | sed -n 's/.*mod \([A-Za-z0-9_]*\) *{.*/|\1/p' | tr -d '\n')
    if [ -n "$stem" ]; then
        inline=$inline$(git grep -h -o -w -E -e "$stem as [A-Za-z_][A-Za-z0-9_]*" "$tree" -- '*.rs' |
            sed 's/.* as /|/' | sort -u | tr -d '\n')
    fi
    via="${stem:+|$stem}$inline"
    while IFS= read -r n; do
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$f" "$n" "$crate" "$kids" "$via" "$root"
    done
}

work=$(mktemp -d "${TMPDIR:-/tmp}/$name.XXXXXX")
trap 'rm -rf "$work"' EXIT
if [ -z "$rev" ]; then
    git ls-files -s '*Cargo.toml'
else
    git ls-tree -r "$rev"
fi | awk '$NF ~ /(^|\/)Cargo\.toml$/ { sub(/\/?Cargo\.toml$/, "", $NF); print $NF }' >"$work/crates"
targets | sort -u >"$work/targets"
if [ ! -s "$work/targets" ]; then
    echo "$name: no \`pub use\` to check, skipped"
    exit 0
fi
: >"$work/table"
cut -f 1 "$work/targets" | uniq | while IFS= read -r f; do
    crate=$(crate_of "$f")
    manifest=$(show "$crate/Cargo.toml" 2>/dev/null) || manifest=
    case "$manifest" in
    "" | *"[workspace]"* | *"proc-macro = true"*)
        echo "$name: $f is not in the merged lint crate, skipped"
        continue
        ;;
    esac
    awk -F '\t' -v f="$f" '$1 == f { print $2 }' "$work/targets" >"$work/these"
    if grep -qxF '*' "$work/these"; then
        echo "$name: $f: glob \`pub use\` not checked"
    fi
    grep -vxF '*' "$work/these" | rows "$f" >>"$work/table" || true
done
[ -s "$work/table" ] || exit 0
cut -f 2 "$work/table" | sort -u >"$work/names"
# Benches are outside the merged crate. Glob `pub use` files can chain a name.
{
    paths -w -F -f "$work/names"
    paths -e 'pub use .*[*]'
} | grep -v -E '(^|/)benches/' | sort -u >"$work/files"
dump "$work/files" | scan uses "$work/table" | sort -u >"$work/used"
git diff --name-only "$range" >"$work/changed"
fail=0
cut -f 1,2 "$work/table" | sort -u | comm -23 - "$work/used" >"$work/unused"
while IFS="$(printf '\t')" read -r f n; do
    if [ -n "$(paths -w -e "trait $n")" ]; then
        echo "$name: $f: \`$n\` is a trait, method calls do not name it, not checked"
        continue
    fi
    if grep -qxF "$f" "$work/changed"; then
        echo "$name: $f: no workspace file uses \`pub use\` name \`$n\`"
        fail=1
    else
        echo "$name: $f: no workspace file uses \`pub use\` name \`$n\` (advisory: file not in this change)"
    fi
done <"$work/unused"
if [ "$fail" = 0 ]; then
    echo "$name: $(wc -l <"$work/table" | tr -d ' ') re-exported names checked"
    exit 0
fi
echo "$name: remove these re-exports, or check with the merged lint as CI does:"
echo "  cargo run -q -p tessera-publish -- --lint"
echo "  tools/scripts/merged-lint.sh"
exit 1
