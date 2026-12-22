#!/bin/bash
# pack.sh — build the self-extracting .run installer for llamacpp-mars.
#
# Implements the workspace binary-package convention (mars-hpcc-dev-overview,
# references/binary-package-install.md):
#   - clean install: everything lives in /opt/llamacpp-mars (bin/lib/VERSION +
#     env.sh + uninstall.sh + install-manifest.txt + install.log + .installed);
#     nothing is written to /opt/hpcc, /opt/htdriver, /usr/local, ~/.bashrc;
#   - environment: single marker block in /etc/profile.d/llamacpp-mars.sh
#     (removed on uninstall; file deleted if the block empties it);
#   - prerequisites: Mars GPU driver (/opt/htdriver) + HPCC SDK (/opt/hpcc),
#     checked by preflight.sh with guidance, never auto-installed;
#   - clean uninstall: manifest-driven, zero residue;
#   - self-contained: one .run, offline, no build tools needed.
#
# Usage (build machine, after mars/build_cmake.sh + mars/package.sh):
#   bash mars/pack.sh                      # uses dist/*-linux-x86_64.tar.gz
#   TARBALL=dist/xxx.tar.gz bash mars/pack.sh
#
# Output: dist/llamacpp-mars-<version>-hpcc<SDK>-x86_64.run (+ .sha256)
set -eu

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
DIST=${DIST:-$REPO/dist}
HPCC=${HPCC_PATH:-/opt/hpcc}
PREFIX_DEFAULT=/opt/llamacpp-mars
PROJECT=llamacpp-mars
MARKER="__LLAMACPP_MARS_PAYLOAD__"
PROFILE_D_DEFAULT=/etc/profile.d/llamacpp-mars.sh

SRC=${TARBALL:-$(ls -1 "$DIST"/llama-cpp-mars-v*-linux-x86_64.tar.gz 2>/dev/null | tail -1)}
[ -n "${SRC:-}" ] && [ -f "$SRC" ] || { echo "ERROR: package tarball not found; run mars/package.sh first" >&2; exit 1; }

# version/sdk from the tarball name: llama-cpp-mars-v<ver>-hpcc<SDK>-linux-x86_64.tar.gz
STEM=$(basename "$SRC" | sed -n 's/^llama-cpp-mars-\(v[^ ]*\)-linux-x86_64\.tar\.gz$/\1/p')
[ -n "$STEM" ] || { echo "ERROR: cannot parse version from $SRC" >&2; exit 1; }
VERSION=${VERSION:-$(echo "$STEM" | sed -n 's/^\(v[^-]*\)-hpcc.*$/\1/p')}
SDK=${SDK:-$(echo "$STEM" | sed -n 's/^v[^-]*-hpcc\(.*\)$/\1/p')}
[ -n "$SDK" ] || SDK=$(sed -n 's/^Version://p' "$HPCC/Version.txt" 2>/dev/null || echo unknown)
OUT="$DIST/$PROJECT-$VERSION-hpcc$SDK-x86_64.run"

echo "== inputs:  $SRC"
echo "== version: $VERSION  sdk: $SDK"
echo "== output:  $OUT"

# ---- 1. staging -------------------------------------------------------------
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/root"

# package payload: bin/ + lib/ + VERSION from the release tarball
mkdir -p "$STAGE/pkg"
tar -xzf "$SRC" -C "$STAGE/pkg" --strip-components=1
tar -czf "$STAGE/root/package.tar.gz" -C "$STAGE/pkg" bin lib VERSION 2>/dev/null \
    || { echo "ERROR: tarball layout unexpected (need bin/ lib/ VERSION)" >&2; exit 1; }

# ---- 2. preflight.sh (generated) --------------------------------------------
cat > "$STAGE/root/preflight.sh" <<'PREFLIGHT'
#!/bin/bash
# Prerequisite check: Mars GPU driver + HPCC SDK. Guidance only, never installs.
set -u
fail=0

# --- driver ---
DRIVER_OK=0
if [ -d /opt/htdriver ]; then
    DRIVER_OK=1
elif command -v ht-smi >/dev/null 2>&1; then
    DRIVER_OK=1
fi
if [ "$DRIVER_OK" != 1 ]; then
    echo "ERROR: Mars GPU driver not found (/opt/htdriver missing, ht-smi not in PATH)." >&2
    echo "  Install the Mars GPU driver first:" >&2
    echo "    mars-driver-<model>-x.x.x.x-deb-x86_64.run" >&2
    fail=1
elif ! lsmod 2>/dev/null | grep -q mars; then
    echo "WARNING: driver directory present but 'mars' kernel module not listed by lsmod." >&2
    echo "  Load the driver (or check lsmod | grep mars) before running workloads." >&2
fi

# --- SDK ---
if [ -f /opt/hpcc/Version.txt ]; then
    echo "SDK OK: /opt/hpcc ($(sed -n 's/^Version://p' /opt/hpcc/Version.txt 2>/dev/null))"
else
    echo "ERROR: HPCC SDK not found at /opt/hpcc (no Version.txt)." >&2
    echo "  Install the HPCC SDK first:" >&2
    echo "    hpcc-sdk-<model>-x.x.x.x-deb-x86_64.tar.xz  ->  hthpcc-sdk-install.sh" >&2
    fail=1
fi

# htcc availability (best effort; compiler not required at runtime)
if command -v htcc >/dev/null 2>&1 || [ -x /opt/hpcc/bin/htcc ]; then
    :
else
    echo "NOTE: htcc not found in PATH (runtime does not require it)." >&2
fi

if [ "$fail" = 1 ]; then
    echo "" >&2
    echo "Preflight failed: install the missing prerequisite(s) above, then re-run this installer." >&2
    exit 1
fi
echo "Preflight OK: driver + SDK present."
exit 0
PREFLIGHT
chmod +x "$STAGE/root/preflight.sh"

# ---- 3. install.sh (generated; runs from the extracted payload) -------------
cat > "$STAGE/root/install.sh" <<INSTALL
#!/bin/bash
# llamacpp-mars installer (inside the .run payload).
# Installs into \${PREFIX:-$PREFIX_DEFAULT}; environment goes to a single
# marker block in \${PROFILE_D:-$PROFILE_D_DEFAULT} (never ~/.bashrc).
set -eu

PREFIX="\${PREFIX:-$PREFIX_DEFAULT}"
PROFILE_D="\${PROFILE_D:-$PROFILE_D_DEFAULT}"
HERE="\$(cd "\$(dirname "\$0")" && pwd)"
MARK_BEGIN="# >>> llamacpp-mars (managed by $PREFIX_DEFAULT/uninstall.sh) >>>"
MARK_END="# <<< llamacpp-mars <<<"
VERSION="$VERSION"
SDK="$SDK"

echo "== llamacpp-mars $VERSION (hpcc $SDK) installer"

# ---- preflight (driver + SDK) ----
bash "\$HERE/preflight.sh" || exit 1

# ---- write-access checks (root needed for /opt + /etc/profile.d) ----
if [ ! -w "\$(dirname "\$PREFIX")" ]; then
    echo "ERROR: cannot write to \$(dirname "\$PREFIX") — re-run with sudo (or set PREFIX= to a user directory)." >&2
    exit 1
fi
if [ ! -w "\$(dirname "\$PROFILE_D")" ]; then
    echo "ERROR: cannot write to \$(dirname "\$PROFILE_D") — re-run with sudo (or set PROFILE_D= for testing)." >&2
    exit 1
fi

# ---- refuse to clobber an existing install (FORCE=1 to override) ----
if [ -f "\$PREFIX/.installed" ] && [ "\${FORCE:-0}" != 1 ]; then
    echo "ERROR: \$PREFIX is already an llamacpp-mars install (\$PREFIX/.installed exists)." >&2
    echo "  Uninstall first:  cd \$PREFIX && sudo ./uninstall.sh" >&2
    echo "  Or override:       FORCE=1 sudo -E bash this-installer.run" >&2
    exit 1
fi
[ "\${FORCE:-0}" = 1 ] && rm -rf "\$PREFIX"

# ---- unpack ----
mkdir -p "\$PREFIX"
tar -xzf "\$HERE/package.tar.gz" -C "\$PREFIX"
chmod 755 "\$PREFIX"/bin/* 2>/dev/null || true
chmod 644 "\$PREFIX"/lib/* 2>/dev/null || true
chmod -R a+rX "\$PREFIX/lib" 2>/dev/null || true

# ---- env.sh (single environment entry point inside the prefix) ----
# echo-based (no nested heredoc): runtime-literal vars stay literal for the
# env.sh consumer; only \$PREFIX expands at install time.
{
    echo '# llamacpp-mars environment (managed; source this or the profile.d block)'
    echo "export LLAMA_MARS_HOME=\"\$PREFIX\""
    echo 'export HPCC_PATH="\${HPCC_PATH:-/opt/hpcc}"'
    echo 'export PATH="\$LLAMA_MARS_HOME/bin:\$PATH"'
    echo 'export LD_LIBRARY_PATH="\$LLAMA_MARS_HOME/lib:\$HPCC_PATH/lib:\$HPCC_PATH/ompi/lib:\$HPCC_PATH/htgpu_llvm/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"'
} > "\$PREFIX/env.sh"

# ---- profile.d marker block (the ONLY shell-config write) ----
touch "\$PROFILE_D"
# idempotent: drop any previous marker block first (awk = marker-safe)
if grep -qF "\$MARK_BEGIN" "\$PROFILE_D"; then
    _tmp=\$(mktemp)
    awk -v b="\$MARK_BEGIN" -v e="\$MARK_END" '
        index(\$0, b) { skip=1; next }
        skip && index(\$0, e) { skip=0; next }
        !skip { print }
    ' "\$PROFILE_D" > "\$_tmp"
    cat "\$_tmp" > "\$PROFILE_D"
    rm -f "\$_tmp"
fi
{
    echo ""
    echo "\$MARK_BEGIN"
    echo "export LLAMA_MARS_HOME=\"\$PREFIX\""
    echo "[ -s \"\\\$LLAMA_MARS_HOME/env.sh\" ] && . \"\\\$LLAMA_MARS_HOME/env.sh\""
    echo "\$MARK_END"
} >> "\$PROFILE_D"
chmod 644 "\$PROFILE_D"

# ---- ship the uninstaller with the installation ----
cp -f "\$HERE/uninstall.sh" "\$PREFIX/uninstall.sh"
chmod +x "\$PREFIX/uninstall.sh"

# ---- install manifest (uninstall reads it) ----
{
    echo "# llamacpp-mars install manifest (generated \$(date -u +%Y-%m-%dT%H:%M:%SZ))"
    echo "\$PROFILE_D"
    echo "\$PREFIX"
} > "\$PREFIX/install-manifest.txt"

# ---- .installed marker ----
{
    echo "project=llamacpp-mars"
    echo "version=$VERSION"
    echo "sdk=$SDK"
    echo "prefix=\$PREFIX"
    echo "profile_d=\$PROFILE_D"
    echo "installed_at=\$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "payload_sha256=\$(sha256sum "\$HERE/package.tar.gz" | awk '{print \$1}')"
} > "\$PREFIX/.installed"

# ---- install log (append) ----
{
    echo "[\$(date -u +%Y-%m-%dT%H:%M:%SZ)] install version=$VERSION sdk=$SDK prefix=\$PREFIX profile_d=\$PROFILE_D force=\${FORCE:-0}"
} >> "\$PREFIX/install.log"

# ---- smoke: ldd self-containment (with env) + tool version ----
echo "== smoke checks"
MISSING=\$(env -i HOME="\$HOME" bash -c ". '\$PREFIX/env.sh'; ldd '\$PREFIX/bin/llama-cli' 2>/dev/null" | grep -c "not found" || true)
if [ "\$MISSING" = 0 ]; then
    echo "  ldd bin/llama-cli: no missing libraries (self-contained)"
else
    echo "  WARNING: \$MISSING missing libraries in ldd (check SDK presence)"
fi
if "\$PREFIX/bin/llama-cli" --version >/dev/null 2>&1; then
    echo "  llama-cli --version: OK"
else
    echo "  WARNING: llama-cli --version failed (check SDK/driver)"
fi

echo ""
echo "== installed: \$PREFIX"
echo "==   activate now:  source $PROFILE_D_DEFAULT"
echo "==   (new terminals pick it up automatically)"
echo "==   uninstall:     cd $PREFIX_DEFAULT && sudo ./uninstall.sh"
exit 0
INSTALL
chmod +x "$STAGE/root/install.sh"

# ---- 4. uninstall.sh (generated; installed into the prefix) -----------------
cat > "$STAGE/root/uninstall.sh" <<UNINST
#!/bin/bash
# llamacpp-mars uninstaller (lives in the install directory).
# Usage: cd $PREFIX_DEFAULT && sudo ./uninstall.sh
# Manifest-driven: reads .installed + install-manifest.txt; removes the
# profile.d marker block (deletes the file if it empties) and the prefix.
# Never touches the driver, the SDK, or user data.
set -u
HERE="\$(cd "\$(dirname "\$0")" && pwd)"

if [ ! -f "\$HERE/.installed" ]; then
    echo "ERROR: \$HERE/.installed not found — not an llamacpp-mars install directory." >&2
    echo "  Refusing to guess the removal scope." >&2
    exit 1
fi

PREFIX=\$(grep '^prefix=' "\$HERE/.installed" | cut -d= -f2-)
PROFILE_D=\$(grep '^profile_d=' "\$HERE/.installed" | cut -d= -f2-)
MARK_BEGIN="# >>> llamacpp-mars (managed by $PREFIX_DEFAULT/uninstall.sh) >>>"
MARK_END="# <<< llamacpp-mars <<<"

echo "== llamacpp-mars uninstall"

# 1) remove the profile.d marker block (file deleted if it becomes empty)
if [ -n "\$PROFILE_D" ] && [ -f "\$PROFILE_D" ]; then
    if grep -qF "\$MARK_BEGIN" "\$PROFILE_D"; then
        _tmp=\$(mktemp)
        awk -v b="\$MARK_BEGIN" -v e="\$MARK_END" '
            index(\$0, b) { skip=1; next }
            skip && index(\$0, e) { skip=0; next }
            !skip { print }
        ' "\$PROFILE_D" > "\$_tmp"
        if grep -qv '^[[:space:]]*$' "\$_tmp"; then
            cat "\$_tmp" > "\$PROFILE_D"
            echo "== removed marker block from \$PROFILE_D"
        else
            rm -f "\$PROFILE_D"
            echo "== removed \$PROFILE_D (block was its only content)"
        fi
        rm -f "\$_tmp"
    else
        echo "== no marker block in \$PROFILE_D (nothing to remove)"
    fi
fi

# 2) remove the install prefix
if [ -n "\$PREFIX" ] && [ -d "\$PREFIX" ]; then
    rm -rf "\$PREFIX"
    echo "== removed \$PREFIX"
else
    echo "== \$PREFIX not present (nothing to remove)"
fi

# 3) verify
_residue=0
[ -d "\$PREFIX" ] && { echo "WARNING: \$PREFIX still exists" >&2; _residue=1; }
if [ -n "\$PROFILE_D" ] && [ -f "\$PROFILE_D" ] && grep -qF "\$MARK_BEGIN" "\$PROFILE_D"; then
    echo "WARNING: marker block still in \$PROFILE_D" >&2; _residue=1
fi
if [ "\$_residue" = 0 ]; then
    echo "== uninstall complete: zero residue"
else
    echo "== uninstall finished with warnings (see above)" >&2
fi
exit 0
UNINST
chmod +x "$STAGE/root/uninstall.sh"

# ---- 5. payload tar.xz + .run assembly --------------------------------------
tar -cJf "$STAGE/payload.tar.xz" -C "$STAGE/root" .

{
    cat <<HEADER
#!/bin/sh
# llamacpp-mars $VERSION (hpcc $SDK) self-extracting installer (.run).
#
# Prerequisites (checked by the package preflight, never auto-installed):
#   - Mars GPU driver at /opt/htdriver
#   - HPCC SDK at /opt/hpcc
#
# Usage:
#   sudo bash $(basename "$OUT")                 # install to $PREFIX_DEFAULT
#   cd $PREFIX_DEFAULT && sudo ./uninstall.sh    # uninstall
#
# Environment overrides (testing): PREFIX=, PROFILE_D=, FORCE=1, HPCC_PATH=.
set -e

SELF="\$0"
_line=\$(grep -an '^$MARKER\$' "\$SELF" | head -1 | cut -d: -f1)
if [ -z "\$_line" ]; then
    echo "ERROR: payload marker not found — file corrupted?" >&2
    exit 1
fi

TMP=\$(mktemp -d)
trap 'rm -rf "\$TMP"' EXIT INT TERM
tail -n +\$((_line + 1)) "\$SELF" | tar -xJf - -C "\$TMP"
exec bash "\$TMP/install.sh" "\$@"
HEADER
    # unreachable: the header above execs before reaching the payload
    echo "exit 0"
    echo "$MARKER"
} > "$OUT"
cat "$STAGE/payload.tar.xz" >> "$OUT"
chmod +x "$OUT"

# ---- 6. integrity sidecar + sanity ------------------------------------------
( cd "$DIST" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256" )
echo "== built: $OUT ($(stat -c %s "$OUT") bytes)"
cat "$DIST/$(basename "$OUT").sha256"

# sanity: no build-machine absolute paths leaked into the generated scripts
if grep -l "$REPO" "$STAGE/root/"*.sh >/dev/null 2>&1; then
    echo "WARNING: build-machine path found in generated scripts" >&2
fi
# sanity: .run header parses and marker resolves
_hl=$(grep -an "^$MARKER\$" "$OUT" | head -1 | cut -d: -f1)
echo "== header sanity: marker at line $_hl; header tail test:"
tail -n +"$((_hl + 1))" "$OUT" | tar -tJf - 2>/dev/null | head -4 | sed 's/^/   payload: /'
