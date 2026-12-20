#!/bin/bash
# Package the CMake build output into a distributable release tarball.
# Run on the build machine after mars/build_cmake.sh.
#
# Output: dist/llama-cpp-mars-v<VERSION>-hpcc<SDK>-linux-x86_64.tar.gz
# Layout: bin/ (tools) + lib/ (shared libs) + VERSION
#
# Env overrides: VERSION, SDK, BUILD, OUT, INCLUDE_TEST_BINARIES=1
set -eu

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
BUILD=${BUILD:-$REPO/build-cmake}
OUT=${OUT:-$REPO/dist}
HPCC=${HPCC_PATH:-/opt/hpcc}
INCLUDE_TEST_BINARIES=${INCLUDE_TEST_BINARIES:-0}

[ -d "$BUILD/bin" ] || { echo "ERROR: $BUILD/bin not found; run mars/build_cmake.sh first" >&2; exit 1; }

# ---- version detection ----
VERSION=${VERSION:-$(sed -n 's/^set(LLAMA_VERSION_MAJOR \([0-9]*\)).*/\1/p; s/^set(LLAMA_VERSION_MINOR \([0-9]*\)).*/\1/p; s/^set(LLAMA_VERSION_PATCH \([0-9]*\)).*/\1/p' "$REPO/CMakeLists.txt" | paste -sd. -)}
[ -n "${VERSION:-}" ] || { echo "ERROR: cannot detect VERSION; set VERSION=x.y.z" >&2; exit 1; }
if [ -z "${SDK:-}" ]; then
    SDK=$(sed -n 's/^Version://p' "$HPCC/Version.txt" 2>/dev/null || true)
fi
[ -n "${SDK:-}" ] || { echo "ERROR: cannot detect HPCC SDK version; set SDK=x.y.z.w" >&2; exit 1; }

NAME="llama-cpp-mars-v${VERSION}-hpcc${SDK}-linux-x86_64"
STAGE="$OUT/stage/$NAME"

# ---- collect ----
rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/lib"

for t in llama-cli llama-server llama-bench llama-perplexity llama-quantize; do
    [ -f "$BUILD/bin/$t" ] || { echo "ERROR: missing $BUILD/bin/$t" >&2; exit 1; }
    install -m 755 "$BUILD/bin/$t" "$STAGE/bin/"
done

# all shared libs (ggml/llama/mtmd + tool impl libs) stay together in lib/;
# install.sh puts lib/ (and bin/) on LD_LIBRARY_PATH so the build-time
# RUNPATH entries are never consulted. cp -a keeps .so symlinks as symlinks
# (install would dereference them and triple-copy the big fatbin libs).
found=0
for f in "$BUILD/bin/"*.so*; do
    [ -e "$f" ] || continue
    cp -a "$f" "$STAGE/lib/"
    found=1
done
[ "$found" = 1 ] || { echo "ERROR: no shared libs in $BUILD/bin" >&2; exit 1; }

if [ "$INCLUDE_TEST_BINARIES" = 1 ] && [ -f "$REPO/test-backend-ops" ]; then
    install -m 755 "$REPO/test-backend-ops" "$STAGE/bin/"
fi

# ---- VERSION file ----
{
    echo "package=$NAME"
    echo "llama_cpp_version=$VERSION"
    echo "hpcc_sdk_version=$SDK"
    echo "arch=linux-x86_64"
    echo "built=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [ -d "$REPO/.git" ]; then
        echo "git_commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    fi
} > "$STAGE/VERSION"

# ---- tar ----
mkdir -p "$OUT"
TARBALL="$OUT/$NAME.tar.gz"
rm -f "$TARBALL"
tar -czf "$TARBALL" -C "$OUT/stage" "$NAME"
rm -rf "$OUT/stage"

echo "OK: $TARBALL ($(du -h "$TARBALL" | cut -f1))"
echo "contents:"
tar -tzf "$TARBALL" | sed 's|^|  |' | head -40