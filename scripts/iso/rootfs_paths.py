"""Resolve paths inside a private, rootless image staging tree."""

import os
import stat
from collections import deque
from pathlib import Path


def safe_dest_path(rootfs: Path, rel: str, *, follow_leaf: bool = False, create_parents: bool = True) -> Path:
    """Walk a relative path as in a chroot, without following host symlinks.

    Normally the final component is left for the caller to unlink or lstat.
    Follow it explicitly for directory operations and read-only lookups.
    """
    if not rel or rel.startswith("/") or "\0" in rel or ".." in rel.split("/"):
        raise ValueError(f"unsafe rootfs path: {rel!r}")
    parts = Path(rel).parts
    if not parts:
        raise ValueError(f"empty rootfs path: {rel!r}")
    root = rootfs.resolve()
    current = root
    pending = deque(parts if follow_leaf else parts[:-1])
    hops = 0
    while pending:
        component = pending.popleft()
        if component in ("", "."):
            continue
        if component == "..":
            if current == root:
                raise RuntimeError(f"symlink escape from rootfs: {rel!r}")
            current = current.parent
            continue
        child = current / component
        try:
            mode = child.lstat().st_mode
        except FileNotFoundError:
            current = child
            continue
        if stat.S_ISLNK(mode):
            hops += 1
            if hops > 40:
                raise RuntimeError(f"symlink loop in rootfs: {rel!r}")
            target = os.readlink(child)
            if target.startswith("/"):
                current = root
            pending.extendleft(reversed(target.split("/")))
            continue
        if (pending or not follow_leaf) and not stat.S_ISDIR(mode):
            raise RuntimeError(f"non-directory parent component in rootfs: {rel!r}")
        current = child

    dest = current if follow_leaf else current / parts[-1]
    if create_parents and dest != root:
        dest.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    return dest


def fresh_file(rootfs: Path, rel: str) -> Path:
    """Replace a leaf without writing through a pre-existing symlink or hardlink."""
    dest = safe_dest_path(rootfs, rel)
    dest.unlink(missing_ok=True)
    return dest
