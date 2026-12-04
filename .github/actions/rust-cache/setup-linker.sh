#!/usr/bin/env bash
# Configures a fixed Linux linker wrapper that uses lld when present.
# Exports CARGO_TARGET_*_LINKER into GITHUB_ENV so Actions caches and R2
# sccache share an identical `-C linker=` flag across runners.
set -euo pipefail

os_name=${OS_NAME:-$(uname -s)}
arch_name=${ARCH_NAME:-$(uname -m)}

case "$os_name" in
Linux) ;;
*) exit 0 ;;
esac

linker="$HOME/.cache/tessera-linker.sh"
mkdir -p "$HOME/.cache"
cat > "$linker" <<'EOF'
#!/bin/sh
if command -v clang >/dev/null 2>&1 && command -v ld.lld >/dev/null 2>&1; then
    exec clang -fuse-ld=lld "$@"
fi
exec cc "$@"
EOF
chmod +x "$linker"

case "$arch_name" in
X64 | x86_64)
    printf 'CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=%s\n' "$linker" >> "$GITHUB_ENV"
    ;;
ARM64 | aarch64 | arm64)
    printf 'CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=%s\n' "$linker" >> "$GITHUB_ENV"
    ;;
esac
