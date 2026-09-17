#!/usr/bin/env bash
# Reproduce the shared Symbolica 3 development kernel used by oneloopmaster.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .deps
oneloop_rev=5c7fd5d865601689bcd4644ad46a4736e8ba1ecd
symbolica_rev=fb845d34bda8ccf1fedef6544d3aa46dc24944e3

fetch_tree() {
    local url="$1" destination="$2" checksum="${3:-}"
    if [[ -d "$destination" ]]; then return; fi
    local staging
    staging=$(mktemp -d .deps/download.XXXXXX)
    curl --fail --location --retry 3 "$url" --output "$staging/source.tar.gz"
    if [[ -n "$checksum" ]]; then
        echo "$checksum  $staging/source.tar.gz" | sha256sum --check
    fi
    mkdir "$staging/tree"
    tar -xzf "$staging/source.tar.gz" --strip-components=1 -C "$staging/tree"
    mv "$staging/tree" "$destination"
}

fetch_tree "https://api.github.com/repos/alphal00p/oneloopmaster/tarball/$oneloop_rev" .deps/oneloopmaster
fetch_tree "https://api.github.com/repos/symbolica-dev/symbolica/tarball/$symbolica_rev" .deps/symbolica-dev-v3
fetch_tree "https://static.crates.io/crates/symjit/symjit-2.24.1.crate" .deps/symjit-2.24.1-patched \
    9c1ead707a367a48f864f40b8c42a4882c0a9f0a2f183611e86a6e8cfe353da9

apply_once() {
    local tree="$1" patch="$2"
    # An isolated Git root is essential: otherwise git apply finds triangler's
    # parent repository and silently skips paths outside this subdirectory.
    if [[ ! -d "$tree/.git" ]]; then git -C "$tree" init --quiet; fi
    if git -C "$tree" apply --reverse --check "$patch" 2>/dev/null; then return; fi
    git -C "$tree" apply --check "$patch"
    git -C "$tree" apply "$patch"
}
apply_once .deps/symbolica-dev-v3 ../oneloopmaster/patches/symbolica-dev.patch
apply_once .deps/symjit-2.24.1-patched ../oneloopmaster/patches/symjit-2.24.1.patch
apply_once .deps/oneloopmaster ../../native/oneloop-lazy-jit.patch
cp native/Cargo.lock .deps/oneloopmaster/python/host/Cargo.lock

# The host owns symbolica.core. Remove the old distribution before installing it.
if [[ -x .venv/bin/python ]] && uv pip show --python .venv/bin/python symbolica >/dev/null 2>&1; then
    uv pip uninstall --python .venv/bin/python symbolica
fi
uv sync --all-extras --reinstall-package triangler
