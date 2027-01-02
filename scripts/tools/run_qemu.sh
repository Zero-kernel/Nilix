#!/usr/bin/env bash
# Keep the private ESP and disk alive for exactly this QEMU invocation.
# Usage: run_qemu.sh ESP [--block] QEMU [args...]
set -euo pipefail
src=${1:?missing ESP}
shift
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/nilix-run.XXXXXXXX") || exit 1
[[ -n "$run_dir" && -d "$run_dir" ]] || exit 1
trap 'rm -rf -- "$run_dir"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

esp=$(TMPDIR="$run_dir" sh scripts/tools/esp_run_copy.sh "$src") || exit 1
[[ "$esp" == "$run_dir"/nilix-esp.* && -d "$esp" ]] || exit 1
drives=(-drive "format=raw,file=fat:rw:$esp")
if [[ $1 == --block ]]; then
    shift
    disk="$run_dir/disk-ext2.img"
    if [[ -n "${PERSISTENT_DISK:-}" ]]; then
        if [[ ! -f "$PERSISTENT_DISK" || "$PERSISTENT_DISK" -ef disk-ext2.img ]]; then
            echo "PERSISTENT_DISK must name an existing user disk distinct from disk-ext2.img" >&2
            exit 1
        fi
        user_disk=$(realpath -e -- "$PERSISTENT_DISK") || exit 1
        ln -s -- "$user_disk" "$disk"
    else
        cp --reflink=auto -- "${BLOCK_DISK:-disk-ext2.img}" "$disk"
    fi
    # All fsck, journal and guest writes now target the selected disk.
    make --no-print-directory -C "$run_dir" -f "$PWD/Makefile" ensure-ext3-image
    drives+=(-drive "if=none,file=$disk,format=raw,id=vdisk0,cache=writeback,discard=unmap")
fi
qemu=$1
shift
"$qemu" "${drives[@]}" "$@"
