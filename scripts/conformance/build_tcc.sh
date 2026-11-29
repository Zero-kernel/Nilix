#!/usr/bin/env bash
# Fetch and build a pinned dynamically linked musl ET_DYN PIE TinyCC (tcc)
# configured for Nilix guest paths (/mnt/test/lib, /mnt/test/include).
# Source and build artifacts live under target/conformance and are never committed.
set -euo pipefail

ROOT="$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")"
OUT_ROOT_ARG="${1:-$ROOT/target/conformance}"
mkdir -p "$OUT_ROOT_ARG"
OUT_ROOT="$(realpath "$OUT_ROOT_ARG")"
MAX_EXEC_BYTES="${TCC_MAX_EXEC_BYTES:-16777216}"

for tool in musl-gcc make ar readelf stat sha256sum; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "TCC-BUILD ERROR: $tool not found in PATH" >&2
        exit 2
    fi
done

SRC_DIR="$(bash "$ROOT/scripts/conformance/fetch.sh" tinycc "$OUT_ROOT" | tail -n 1)"
BUILD_DIR="$OUT_ROOT/build/tcc"
BIN_OUT="$BUILD_DIR/tcc"
LIB_OUT="$BUILD_DIR/libtcc1.a"
INC_OUT="$BUILD_DIR/include"

BUILD_SIG="$(printf '%s\n' \
    "src=$(cat "$SRC_DIR/.fetched-"* 2>/dev/null || echo unknown)" \
    "prefix=/mnt/test" \
    "tccdir=/mnt/test/lib/tcc" \
    "sysinclude=/mnt/test/lib/tcc/include:/mnt/test/include" \
    "libpaths=/mnt/test/lib" \
    "crtprefix=/mnt/test/lib" \
    "elfinterp=/lib/ld-musl-x86_64.so.1" \
    "config=musl,bcheck=no,backtrace=no,pie" \
    | sha256sum | awk '{print $1}')"
STAMP="$BUILD_DIR/.built-$BUILD_SIG"

if [ -x "$BIN_OUT" ] && [ -f "$LIB_OUT" ] && [ -d "$INC_OUT" ] && [ -f "$STAMP" ]; then
    sz="$(stat -c '%s' "$BIN_OUT")"
    if [ "$sz" -gt "$MAX_EXEC_BYTES" ]; then
        echo "TCC-BUILD ERROR: $BIN_OUT size $sz exceeds ceiling $MAX_EXEC_BYTES" >&2
        exit 1
    fi
    echo "TCC-BUILD CACHED bin=$BIN_OUT size=$sz"
    exit 0
fi

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

(
    cd "$BUILD_DIR"
    "$SRC_DIR/configure" \
        --cc=musl-gcc \
        --extra-cflags="-fPIE -O2" \
        --extra-ldflags="-pie" \
        --prefix=/mnt/test \
        --tccdir=/mnt/test/lib/tcc \
        --sysincludepaths="/mnt/test/lib/tcc/include:/mnt/test/include" \
        --libpaths="/mnt/test/lib" \
        --crtprefix="/mnt/test/lib" \
        --elfinterp="/lib/ld-musl-x86_64.so.1" \
        --config-musl \
        --config-bcheck=no \
        --config-backtrace=no >/dev/null
    make x86_64-libtcc1-usegcc=yes -j"$(nproc)" tcc libtcc1.a >/dev/null
)

mkdir -p "$INC_OUT"
cp -a "$SRC_DIR/include/." "$INC_OUT/"

if ! readelf -h "$BIN_OUT" | grep -q 'Type:[[:space:]]*DYN'; then
    echo "TCC-BUILD ERROR: $BIN_OUT is not ET_DYN" >&2
    exit 1
fi
if ! readelf -l "$BIN_OUT" | grep -q 'Requesting program interpreter:.*ld-musl-x86_64\.so\.1'; then
    echo "TCC-BUILD ERROR: $BIN_OUT is missing musl PT_INTERP" >&2
    exit 1
fi
if [ ! -f "$LIB_OUT" ]; then
    echo "TCC-BUILD ERROR: missing $LIB_OUT" >&2
    exit 1
fi

sz="$(stat -c '%s' "$BIN_OUT")"
if [ "$sz" -gt "$MAX_EXEC_BYTES" ]; then
    echo "TCC-BUILD ERROR: $BIN_OUT size $sz exceeds ceiling $MAX_EXEC_BYTES" >&2
    exit 1
fi

printf '%s\n' "$BUILD_SIG" > "$STAMP"
echo "TCC-BUILD OK bin=$BIN_OUT size=$sz libtcc1=$(stat -c '%s' "$LIB_OUT") sha256=$(sha256sum "$BIN_OUT" | awk '{print $1}')"
