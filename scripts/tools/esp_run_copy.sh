#!/bin/sh
# Copy a complete ESP before giving QEMU a writable virtual FAT. The caller
# owns the returned directory. On any earlier failure this script removes it.
set -eu
src="${1:?source ESP directory required}"
for file in kernel.elf EFI/BOOT/BOOTX64.EFI; do
    if [ ! -f "$src/$file" ] || [ ! -s "$src/$file" ]; then
        echo "esp_run_copy: missing or empty $src/$file" >&2
        exit 1
    fi
done

dst=$(mktemp -d "${TMPDIR:-/tmp}/nilix-esp.XXXXXXXX") || exit 1
[ -n "$dst" ] && [ -d "$dst" ] || exit 1
trap 'rm -rf -- "$dst"' EXIT
trap 'exit 1' HUP INT TERM
# Dereference links so a firmware write cannot reach back into the source.
cp -RL -- "$src/." "$dst/"
diff -qr -- "$src" "$dst" >&2
rm -f -- "$dst/NvVars"
printf '%s\n' "$dst"
trap - EXIT
