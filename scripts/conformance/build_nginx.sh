#!/usr/bin/env bash
# Fetch and build a pinned, unmodified static musl ET_EXEC nginx binary for Nilix (N4.6, #68).
# nginx source and binaries live under target/conformance and are never committed.
set -euo pipefail

ROOT="$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")"
OUT_ROOT_ARG="${1:-$ROOT/target/conformance}"
mkdir -p "$OUT_ROOT_ARG"
OUT_ROOT="$(realpath "$OUT_ROOT_ARG")"
MAX_EXEC_BYTES="${NGINX_MAX_EXEC_BYTES:-16777216}"

for tool in musl-gcc make readelf stat; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "NGINX-BUILD ERROR: $tool not found in PATH" >&2
        exit 2
    fi
done

SRC_DIR="$(bash "$ROOT/scripts/conformance/fetch.sh" nginx "$OUT_ROOT" | tail -n 1)"
BUILD_DIR="$OUT_ROOT/build/nginx"
BIN_OUT="$BUILD_DIR/nginx"
BUILD_SIG="nginx-1.26.3-musl-static-v1"
STAMP="$BUILD_DIR/.built-$BUILD_SIG"

if [ -x "$BIN_OUT" ] && [ -f "$STAMP" ]; then
    echo "NGINX-BUILD CACHED bin=$BIN_OUT size=$(stat -c '%s' "$BIN_OUT")"
    exit 0
fi

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/src"
# Copy unmodified source tree into BUILD_DIR/src so configure/objs stay outside src/.
cp -a "$SRC_DIR/." "$BUILD_DIR/src/"

(
    cd "$BUILD_DIR/src"
    ./configure \
        --prefix=/tmp/nginx \
        --sbin-path=/mnt/test/bin/nginx \
        --conf-path=/tmp/nginx/nginx.conf \
        --pid-path=/tmp/nginx/nginx.pid \
        --error-log-path=/tmp/nginx/error.log \
        --http-log-path=/tmp/nginx/access.log \
        --http-client-body-temp-path=/tmp/nginx/body \
        --http-proxy-temp-path=/tmp/nginx/proxy \
        --http-fastcgi-temp-path=/tmp/nginx/fastcgi \
        --http-uwsgi-temp-path=/tmp/nginx/uwsgi \
        --http-scgi-temp-path=/tmp/nginx/scgi \
        --with-cc=musl-gcc \
        --with-cc-opt="-fno-pie -Os" \
        --with-ld-opt="-static -no-pie" \
        --without-http_rewrite_module \
        --without-http_gzip_module \
        --without-http_proxy_module \
        --without-http_fastcgi_module \
        --without-http_uwsgi_module \
        --without-http_scgi_module \
        --without-http_grpc_module \
        --without-http_memcached_module \
        --without-http_upstream_hash_module \
        --without-http_upstream_ip_hash_module \
        --without-http_upstream_least_conn_module \
        --without-http_upstream_random_module \
        --without-http_upstream_keepalive_module \
        --without-http_upstream_zone_module \
        --without-http_limit_conn_module \
        --without-http_limit_req_module \
        --without-http_geo_module \
        --without-http_map_module \
        --without-http_split_clients_module \
        --without-http_referer_module \
        --without-http_userid_module \
        --without-http_auth_basic_module \
        --without-http_mirror_module \
        --without-http_autoindex_module \
        --without-http_empty_gif_module \
        --without-http_browser_module \
        --without-pcre >/dev/null
    make -j"$(nproc)" >/dev/null
)

cp "$BUILD_DIR/src/objs/nginx" "$BIN_OUT"
chmod 0755 "$BIN_OUT"

if ! readelf -h "$BIN_OUT" | grep -q 'Type:[[:space:]]*EXEC'; then
    echo "NGINX-BUILD ERROR: $BIN_OUT is not ET_EXEC" >&2
    exit 1
fi

sz="$(stat -c '%s' "$BIN_OUT")"
if [ "$sz" -gt "$MAX_EXEC_BYTES" ]; then
    echo "NGINX-BUILD ERROR: $BIN_OUT size $sz exceeds ceiling $MAX_EXEC_BYTES" >&2
    exit 1
fi

printf '%s\n' "$BUILD_SIG" > "$STAMP"
echo "NGINX-BUILD OK bin=$BIN_OUT size=$sz sha256=$(sha256sum "$BIN_OUT" | awk '{print $1}')"
