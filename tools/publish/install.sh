#!/bin/sh
# Installs the tesserax binary from a GitHub release.
# Usage: curl --proto '=https' --tlsv1.2 -LsSf <url>/install.sh | sh
#
# TESSERA_VERSION      the release to install, for example 0.4.3.
#                      `next` is the newest release, prerelease included.
#                      The default is the latest release.
# TESSERA_INSTALL_DIR  the directory for the binary.
#                      The default is ~/.local/bin.
# TESSERA_RELEASES     the releases URL, for a mirror or a test.
# TESSERA_API          the releases API URL that `next` reads.
set -eu

say() {
    echo "tessera-install: $*" >&2
}

fail() {
    say "$@"
    exit 1
}

# Prints the platform part of the release asset name.
platform() {
    os=$(uname -s)
    arch=$(uname -m)
    # A shell under Rosetta reports x86_64 on Apple silicon.
    if [ "$os" = Darwin ] && [ "$arch" = x86_64 ] &&
        [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
        arch=arm64
    fi
    case "$os $arch" in
    "Linux x86_64") echo linux-x64 ;;
    "Linux aarch64" | "Linux arm64") echo linux-arm64 ;;
    "Darwin arm64") echo darwin-arm64 ;;
    *) fail "there is no release binary for $os $arch" ;;
    esac
}

# fetch <url> <file>
fetch() {
    if command -v curl >/dev/null 2>&1; then
        case "$1" in
        https://*) curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$2" "$1" ;;
        *) curl -fsSL -o "$2" "$1" ;;
        esac
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$2" "$1"
    else
        fail "curl or wget is necessary"
    fi
}

# newest <file>: the tag of the first release in an API reply that is not a draft.
# The API lists releases newest first, and `tag_name` comes before `draft`.
newest() {
    tr ',' '\n' < "$1" | awk '
        /^[[:space:]{]*"tag_name":/ { tag = $0; sub(/^[^:]*:[[:space:]]*"/, "", tag); sub(/".*/, "", tag) }
        /^[[:space:]]*"draft":[[:space:]]*false/ && tag != "" { print tag; exit }'
}

# Prints the SHA-256 of a file in hex.
sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d ' ' -f 1
    else
        fail "sha256sum or shasum is necessary"
    fi
}

main() {
    releases=${TESSERA_RELEASES:-https://github.com/kindlingai/tessera/releases}
    version=${TESSERA_VERSION:-}
    dir=${TESSERA_INSTALL_DIR:-$HOME/.local/bin}

    api=${TESSERA_API:-https://api.github.com/repos/kindlingai/tessera/releases}

    name=$(platform)
    name=tesserax-$name

    # The temporary directory is in $dir, so the last `mv` is atomic.
    mkdir -p "$dir"
    tmp=$(mktemp -d "$dir/.tesserax.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT

    if [ "$version" = next ]; then
        fetch "$api" "$tmp/releases" ||
            fail "cannot read $api to find the newest release. Set TESSERA_VERSION to a version"
        version=$(newest "$tmp/releases")
        [ -n "$version" ] || fail "$api lists no published release"
        say "next is $version"
    fi
    if [ -n "$version" ]; then
        from=$releases/download/v${version#v}
    else
        from=$releases/latest/download
    fi

    say "downloading $from/$name"
    fetch "$from/$name" "$tmp/tesserax" ||
        fail "cannot download $from/$name. Set TESSERA_VERSION to install a different release"
    fetch "$from/SHA256SUMS" "$tmp/sums" ||
        fail "cannot download $from/SHA256SUMS"

    want=$(awk -v name="$name" '$2 == name || $2 == "*" name { print $1 }' "$tmp/sums")
    [ -n "$want" ] || fail "SHA256SUMS does not list $name"
    got=$(sha256 "$tmp/tesserax")
    [ "$got" = "$want" ] || fail "the checksum of $name is $got, but SHA256SUMS has $want"

    chmod 755 "$tmp/tesserax"
    line=$("$tmp/tesserax" --version) ||
        fail "$name does not run on this machine. Nothing was installed"
    mv -f "$tmp/tesserax" "$dir/tesserax"
    say "installed $dir/tesserax ($line)"

    # A file named tessera that is not a link is kept.
    if [ -e "$dir/tessera" ] && [ ! -L "$dir/tessera" ]; then
        say "$dir/tessera exists and is not a link, so it was not changed"
    else
        ln -sf tesserax "$dir/tessera"
        say "linked $dir/tessera to tesserax"
    fi

    case ":$PATH:" in
    *":$dir:"*) ;;
    *) say "$dir is not in PATH. Add this line to your shell profile: export PATH=\"$dir:\$PATH\"" ;;
    esac
}

# A partial download has no call to main, so it does nothing.
main "$@"
