#!/usr/bin/env python3
"""Nilix OS Declarative Userspace Block Registry, Resolver & Lockfile Engine (P2).

Single source of truth shared by:
  - Offline Edition image builders (`build_glibc_image.py`, `build_desktop_image.py`)
  - UEFI Live ISO component selector (`build_live_iso.py`)
  - Future runtime `nilixctl block` / `nilixctl apply` / `nilixctl profile` (P3)

Uses only the Python 3.11+ standard library (`tomllib`) with zero third-party
dependencies so CI runners and developer machines require no extra packages.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DISTRO_DIR = REPO_ROOT / "distro"

DEFAULT_KERNEL_ABI_LEVEL = 14
MAX_BOOT_COMPONENTS = 12
MAX_CMDLINE_BYTES = 256
MIN_ESP_MB = 36
MIN_ROOT_MB = 64
# Worst-case base installed cmdline + rollback_from marker reserve (~158 B).
_TYPICAL_BASE_CMDLINE_RESERVE = 160

SUBSTRATE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
BLOCK_ID_RE = re.compile(r"^[a-z0-9]+(\.[a-z0-9_-]+)+$")
PRESET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
PROFILE_ID_RE = re.compile(r"^p[0-9]{4,}$")
UEFI_COMP_ID_RE = re.compile(r"^[a-z0-9_-]{1,24}$")
OCTAL_MODE_RE = re.compile(r"^0?[0-7]{3}$")

VALID_CATEGORIES = frozenset({"core", "display", "desktop", "dev", "app", "service", "toolkit"})
VALID_LIBCS = frozenset({"glibc", "musl"})
VALID_PKG_MANAGERS = frozenset({"deb", "apk", "none"})
VALID_STRATEGIES = frozenset({"overwrite", "if-unmodified", "create-only"})
VALID_KERNEL_CHANNELS = frozenset({"stable", "rolling", "nightly", "pinned"})
VALID_USERSPACE_CHANNELS = frozenset({"verified", "bleeding"})
VALID_CONFIRM_MODES = frozenset({"auto", "manual"})


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def _require_optional_table(doc: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    if key not in doc:
        return {}
    val = doc[key]
    if not isinstance(val, dict):
        raise ValueError(f"{path}: [{key}] must be a TOML table")
    return val


def _validate_trim_globs(globs: tuple[str, ...], path: Path) -> tuple[str, ...]:
    for g in globs:
        if g.startswith("/") or "\\" in g or "\x00" in g:
            raise ValueError(f"{path}: invalid policy.trim_globs entry {g!r}")
        parts = g.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"{path}: policy.trim_globs contains unsafe path component: {g!r}")
    return globs


def _require_schema_v1(doc: dict[str, Any], path: Path) -> None:
    sv = doc.get("schema_version")
    if not _is_strict_int(sv) or sv != 1:
        raise ValueError(f"{path}: schema_version must be integer 1, got {sv!r}")


def _require_str(table: dict[str, Any], key: str, path: Path, *, max_len: int | None = None) -> str:
    val = table.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{path}: {key!r} must be a non-empty string")
    if max_len is not None and len(val) > max_len:
        raise ValueError(f"{path}: {key!r} length {len(val)} exceeds max {max_len}")
    return val


def _require_str_list(table: dict[str, Any], key: str, path: Path, *, default_empty: bool = True) -> tuple[str, ...]:
    if key not in table:
        if default_empty:
            return ()
        raise ValueError(f"{path}: missing required list {key!r}")
    val = table[key]
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ValueError(f"{path}: {key!r} must be a list of non-empty strings")
    return tuple(val)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_target_path(target: str, path: Path) -> str:
    if not isinstance(target, str) or not target.startswith("/"):
        raise ValueError(f"{path}: file target must be an absolute path, got {target!r}")
    if "\x00" in target or "\\" in target or any(ord(c) < 0x20 for c in target):
        raise ValueError(f"{path}: file target contains unsafe characters: {target!r}")
    parts = [p for p in target.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"{path}: file target contains invalid traversal component: {target!r}")
    return "/" + "/".join(parts)


def _resolve_overlay_source(distro_dir: Path, source: str, block_path: Path) -> Path:
    if not isinstance(source, str) or not source.startswith("overlays/") or "\\" in source:
        raise ValueError(f"{block_path}: file source must start with 'overlays/', got {source!r}")
    parts = source.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"{block_path}: file source contains invalid path component: {source!r}")
    overlays_root = (distro_dir / "overlays").resolve()
    candidate = (distro_dir / source).resolve()
    try:
        candidate.relative_to(overlays_root)
    except ValueError as exc:
        raise ValueError(f"{block_path}: overlay source escapes overlays/: {source!r}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"{block_path}: overlay source file not found: {candidate}")
    return candidate


@dataclass(frozen=True)
class SubstrateSpec:
    id: str
    display_name: str
    libc: str
    pkg_manager: str
    arch: str
    coexist_musl_loader: bool
    mirror: str
    suite: str
    components: tuple[str, ...]
    verified_snapshot: str
    index_path: str
    index_sha256: str | None
    exclude_packages: frozenset[str]
    trim_globs: tuple[str, ...]
    source_path: Path
    index_key: str | None = None
    index_key_sha256: str | None = None
    index_signer: str | None = None

    def read_index_key(self) -> bytes:
        """Read only the public key material pinned by the local substrate."""
        if not self.index_key or not self.index_key_sha256:
            raise RuntimeError(f"{self.id}: no pinned index verification key")
        path = self.source_path.parents[1] / "keys/upstream" / self.index_key
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"{self.id}: cannot read pinned index key {path}") from exc
        if _sha256_bytes(data) != self.index_key_sha256:
            raise RuntimeError(f"{self.id}: index key SHA-256 mismatch for {path}")
        return data


@dataclass(frozen=True)
class ManagedFileSpec:
    source: str
    source_abs: Path
    target: str
    mode: str
    strategy: str
    owner_block: str
    sha256: str
    substrates: tuple[str, ...] = ()
    when_blocks: tuple[str, ...] = ()
    unless_blocks: tuple[str, ...] = ()


@dataclass(frozen=True)
class BlockPackagesSpec:
    install: tuple[str, ...] = ()
    pin: dict[str, str] = field(default_factory=dict)
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class BlockSpec:
    id: str
    category: str
    summary: str
    uefi_component_id: str | None
    uefi_default: bool
    uefi_order: int
    substrates: tuple[str, ...]
    min_kernel_abi: int
    requires: tuple[str, ...]
    recommends: tuple[str, ...]
    conflicts: tuple[str, ...]
    provides: tuple[str, ...]
    packages: dict[str, BlockPackagesSpec]
    files: tuple[ManagedFileSpec, ...]
    services_enable: tuple[str, ...]
    cmdline_append: tuple[str, ...]
    estimated_mb: int
    source_path: Path


@dataclass(frozen=True)
class ResolvedProfile:
    name: str
    display_name: str
    edition_slug: str | None
    substrate: SubstrateSpec
    kernel_channel: str
    keep_generations: int
    auto_rollback: bool
    boot_tries: int
    confirm_mode: str
    userspace_channel: str
    recommends: bool
    resolved_blocks: tuple[str, ...]
    disabled_blocks: tuple[str, ...]
    packages: tuple[str, ...]
    package_requesters: dict[str, tuple[str, ...]]
    package_pins: dict[str, str]
    excluded_packages: frozenset[str]
    managed_files: tuple[ManagedFileSpec, ...]
    enabled_services: tuple[str, ...]
    cmdline_append: tuple[str, ...]
    esp_size_mb: int
    root_size_mb: int
    image_outputs: tuple[str, ...]
    boot_menu_label: str
    extra_install: tuple[str, ...]
    profile_exclude: tuple[str, ...]
    system_section: dict[str, Any]
    gui_confirm_grace_secs: int | None = None
    profile_pins: dict[str, str] = field(default_factory=dict)

    def with_extra_install(self, extra_pkgs: tuple[str, ...] | list[str]) -> ResolvedProfile:
        """Return a copy including additional `--extra-pkg` entries (respecting exclusions)."""
        if not extra_pkgs:
            return self
        cleaned: list[str] = []
        for p in extra_pkgs:
            if not isinstance(p, str) or not p.strip():
                raise ValueError(f"invalid extra package name: {p!r}")
            cleaned.append(p.strip())
        new_extra = tuple(dict.fromkeys((*self.extra_install, *cleaned)))
        pkg_order = list(self.packages)
        pkg_req = {k: list(v) for k, v in self.package_requesters.items()}
        for pkg in cleaned:
            if pkg in self.excluded_packages:
                continue
            if pkg not in pkg_req:
                pkg_order.append(pkg)
                pkg_req[pkg] = ["system.extra"]
            elif "system.extra" not in pkg_req[pkg]:
                pkg_req[pkg].append("system.extra")
        return ResolvedProfile(
            name=self.name,
            display_name=self.display_name,
            edition_slug=self.edition_slug,
            substrate=self.substrate,
            kernel_channel=self.kernel_channel,
            keep_generations=self.keep_generations,
            auto_rollback=self.auto_rollback,
            boot_tries=self.boot_tries,
            confirm_mode=self.confirm_mode,
            userspace_channel=self.userspace_channel,
            recommends=self.recommends,
            resolved_blocks=self.resolved_blocks,
            disabled_blocks=self.disabled_blocks,
            packages=tuple(pkg_order),
            package_requesters={k: tuple(v) for k, v in pkg_req.items()},
            package_pins=dict(self.package_pins),
            excluded_packages=self.excluded_packages,
            managed_files=self.managed_files,
            enabled_services=self.enabled_services,
            cmdline_append=self.cmdline_append,
            esp_size_mb=self.esp_size_mb,
            root_size_mb=self.root_size_mb,
            image_outputs=self.image_outputs,
            boot_menu_label=self.boot_menu_label,
            extra_install=new_extra,
            profile_exclude=self.profile_exclude,
            system_section=dict(self.system_section),
            gui_confirm_grace_secs=self.gui_confirm_grace_secs,
            profile_pins=dict(self.profile_pins),
        )


class DistroRegistry:
    """Validated in-memory view of `distro/{substrates,blocks,overlays,presets}`."""

    def __init__(self, distro_dir: Path = DEFAULT_DISTRO_DIR) -> None:
        self.distro_dir = distro_dir.resolve()
        self.substrates: dict[str, SubstrateSpec] = {}
        self.blocks: dict[str, BlockSpec] = {}
        self.presets: dict[str, Path] = {}
        self._load_all()

    def _load_all(self) -> None:
        self._load_substrates()
        self._load_blocks()
        self._load_presets()

    def _load_substrates(self) -> None:
        sub_dir = self.distro_dir / "substrates"
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"missing substrates directory: {sub_dir}")
        for path in sorted(sub_dir.glob("*.toml")):
            doc = tomllib.loads(path.read_text(encoding="utf-8"))
            _require_schema_v1(doc, path)
            sub = doc.get("substrate")
            up = doc.get("upstream")
            pol = doc.get("policy") or {}
            if not isinstance(sub, dict) or not isinstance(up, dict) or not isinstance(pol, dict):
                raise ValueError(f"{path}: missing [substrate] or [upstream] table")

            sid = _require_str(sub, "id", path)
            if not SUBSTRATE_ID_RE.fullmatch(sid) or sid != path.stem:
                raise ValueError(f"{path}: substrate id {sid!r} invalid or does not match filename {path.stem!r}")
            libc = _require_str(sub, "libc", path)
            if libc not in VALID_LIBCS:
                raise ValueError(f"{path}: unsupported libc {libc!r}")
            pkg_mgr = _require_str(sub, "pkg_manager", path)
            if pkg_mgr not in VALID_PKG_MANAGERS:
                raise ValueError(f"{path}: unsupported pkg_manager {pkg_mgr!r}")
            coexist = sub.get("coexist_musl_loader", False)
            if not isinstance(coexist, bool):
                raise ValueError(f"{path}: coexist_musl_loader must be bool")

            idx_sha = up.get("index_sha256")
            if idx_sha is not None:
                if not isinstance(idx_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", idx_sha):
                    raise ValueError(f"{path}: upstream.index_sha256 must be 64-hex string")
            key = up.get("index_key")
            key_sha = up.get("index_key_sha256")
            signer = up.get("index_signer")
            if key is not None or key_sha is not None or signer is not None:
                if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._@+-]*", key):
                    raise ValueError(f"{path}: upstream.index_key must be a public key filename")
                if not isinstance(key_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", key_sha):
                    raise ValueError(f"{path}: upstream.index_key_sha256 must be a 64-hex string")
                if (pkg_mgr == "deb" or signer is not None) and (
                    not isinstance(signer, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", signer)
                ):
                    raise ValueError(f"{path}: upstream.index_signer must be a 40-hex fingerprint")

            spec = SubstrateSpec(
                id=sid,
                display_name=_require_str(sub, "display_name", path),
                libc=libc,
                pkg_manager=pkg_mgr,
                arch=_require_str(sub, "arch", path),
                coexist_musl_loader=coexist,
                mirror=_require_str(up, "mirror", path),
                suite=_require_str(up, "suite", path),
                components=_require_str_list(up, "components", path, default_empty=False),
                verified_snapshot=_require_str(up, "verified_snapshot", path),
                index_path=_require_str(up, "index_path", path),
                index_sha256=idx_sha.lower() if idx_sha else None,
                index_key=key,
                index_key_sha256=key_sha.lower() if key_sha else None,
                index_signer=signer.upper() if signer else None,
                exclude_packages=frozenset(_require_str_list(pol, "exclude_packages", path)),
                trim_globs=_validate_trim_globs(_require_str_list(pol, "trim_globs", path), path),
                source_path=path,
            )
            self.substrates[sid] = spec

        if not self.substrates:
            raise ValueError(f"no substrates found in {sub_dir}")

    def _load_blocks(self) -> None:
        blk_dir = self.distro_dir / "blocks"
        if not blk_dir.is_dir():
            raise FileNotFoundError(f"missing blocks directory: {blk_dir}")

        seen_uefi_ids: dict[str, str] = {}
        for path in sorted(blk_dir.glob("*.toml")):
            doc = tomllib.loads(path.read_text(encoding="utf-8"))
            _require_schema_v1(doc, path)
            blk = doc.get("block")
            compat = doc.get("compatibility")
            if not isinstance(blk, dict) or not isinstance(compat, dict):
                raise ValueError(f"{path}: missing [block] or [compatibility] table")

            bid = _require_str(blk, "id", path)
            if not BLOCK_ID_RE.fullmatch(bid) or bid != path.stem:
                raise ValueError(f"{path}: block id {bid!r} invalid or does not match filename {path.stem!r}")
            category = _require_str(blk, "category", path)
            if category not in VALID_CATEGORIES:
                raise ValueError(f"{path}: invalid block category {category!r}")
            summary = _require_str(blk, "summary", path, max_len=64)
            if any(ord(c) < 0x20 or ord(c) > 0x7E for c in summary):
                raise ValueError(f"{path}: block summary must be printable ASCII")

            uefi_cid = blk.get("uefi_component_id")
            if uefi_cid is not None:
                if not isinstance(uefi_cid, str) or not UEFI_COMP_ID_RE.fullmatch(uefi_cid):
                    raise ValueError(f"{path}: invalid uefi_component_id {uefi_cid!r}")
                if uefi_cid in seen_uefi_ids:
                    raise ValueError(
                        f"{path}: duplicate uefi_component_id {uefi_cid!r} (already used by {seen_uefi_ids[uefi_cid]})"
                    )
                seen_uefi_ids[uefi_cid] = bid

            uefi_default = blk.get("uefi_default", False)
            if not isinstance(uefi_default, bool):
                raise ValueError(f"{path}: uefi_default must be bool")
            uefi_order = blk.get("uefi_order", 100)
            if not _is_strict_int(uefi_order) or uefi_order < 0:
                raise ValueError(f"{path}: uefi_order must be non-negative int")

            substrates = _require_str_list(compat, "substrates", path, default_empty=False)
            for s in substrates:
                if s not in self.substrates:
                    raise ValueError(f"{path}: unknown substrate {s!r} in compatibility.substrates")

            min_abi = compat.get("min_kernel_abi", 1)
            if not _is_strict_int(min_abi) or min_abi < 1:
                raise ValueError(f"{path}: min_kernel_abi must be positive int")

            requires = _require_str_list(compat, "requires", path)
            recommends = _require_str_list(compat, "recommends", path)
            conflicts = _require_str_list(compat, "conflicts", path)
            provides = _require_str_list(compat, "provides", path)

            pkgs_table = doc.get("packages") or {}
            if not isinstance(pkgs_table, dict):
                raise ValueError(f"{path}: [packages] must be a table")
            packages_by_sub: dict[str, BlockPackagesSpec] = {}
            for sub_key, sub_tbl in pkgs_table.items():
                if sub_key not in self.substrates:
                    raise ValueError(f"{path}: [packages.{sub_key}] references unknown substrate")
                if not isinstance(sub_tbl, dict):
                    raise ValueError(f"{path}: [packages.{sub_key}] must be a table")
                install = _require_str_list(sub_tbl, "install", path)
                exclude = _require_str_list(sub_tbl, "exclude", path)
                pin_raw = sub_tbl.get("pin") or {}
                if not isinstance(pin_raw, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) and k and v for k, v in pin_raw.items()
                ):
                    raise ValueError(f"{path}: [packages.{sub_key}.pin] must map pkg -> version strings")
                packages_by_sub[sub_key] = BlockPackagesSpec(install=install, pin=dict(pin_raw), exclude=exclude)

            raw_files = doc.get("files") or []
            if not isinstance(raw_files, list):
                raise ValueError(f"{path}: [[files]] must be a list of tables")
            managed_files: list[ManagedFileSpec] = []
            seen_entries_by_sub: dict[str, dict[str, list[ManagedFileSpec]]] = {}
            for entry in raw_files:
                if not isinstance(entry, dict):
                    raise ValueError(f"{path}: each [[files]] entry must be a table")
                src = _require_str(entry, "source", path)
                src_abs = _resolve_overlay_source(self.distro_dir, src, path)
                target = _normalize_target_path(_require_str(entry, "target", path), path)
                file_subs: tuple[str, ...] = ()
                if "substrates" in entry:
                    file_subs = _require_str_list(entry, "substrates", path, default_empty=False)
                    if not file_subs:
                        raise ValueError(f"{path}: [[files]].substrates must not be empty")
                    for fs in file_subs:
                        if fs not in substrates:
                            raise ValueError(
                                f"{path}: [[files]].substrates references {fs!r} not in compatibility.substrates"
                            )
                when_blocks = _require_str_list(entry, "when_blocks", path)
                unless_blocks = _require_str_list(entry, "unless_blocks", path)
                if set(when_blocks) & set(unless_blocks):
                    raise ValueError(
                        f"{path}: [[files]] for {target!r} has overlapping when_blocks and unless_blocks"
                    )
                mode = _require_str(entry, "mode", path)
                if not OCTAL_MODE_RE.fullmatch(mode):
                    raise ValueError(f"{path}: invalid octal mode {mode!r}")
                strategy = entry.get("strategy", "if-unmodified")
                if strategy not in VALID_STRATEGIES:
                    raise ValueError(f"{path}: invalid file strategy {strategy!r}")
                mf_spec = ManagedFileSpec(
                    source=src,
                    source_abs=src_abs,
                    target=target,
                    mode=mode.zfill(4),
                    strategy=strategy,
                    owner_block=bid,
                    sha256=_sha256_file(src_abs),
                    substrates=file_subs,
                    when_blocks=when_blocks,
                    unless_blocks=unless_blocks,
                )
                effective_subs = file_subs if file_subs else substrates
                for fs in effective_subs:
                    prior_list = seen_entries_by_sub.setdefault(fs, {}).setdefault(target, [])
                    for prev in prior_list:
                        mutually_exclusive = bool(
                            (set(prev.when_blocks) & set(mf_spec.unless_blocks))
                            or (set(prev.unless_blocks) & set(mf_spec.when_blocks))
                        )
                        if not mutually_exclusive:
                            raise ValueError(
                                f"{path}: duplicate [[files]] target {target!r} for substrate {fs!r}"
                            )
                    prior_list.append(mf_spec)
                managed_files.append(mf_spec)

            svc_tbl = doc.get("services") or {}
            if not isinstance(svc_tbl, dict):
                raise ValueError(f"{path}: [services] must be a table")
            services_enable = _require_str_list(svc_tbl, "enable", path)

            boot_tbl = doc.get("boot") or {}
            if not isinstance(boot_tbl, dict):
                raise ValueError(f"{path}: [boot] must be a table")
            cmdline_append = _require_str_list(boot_tbl, "cmdline_append", path)
            for tok in cmdline_append:
                if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) > 0x7E for ch in tok):
                    raise ValueError(f"{path}: boot.cmdline_append token must be printable non-space ASCII: {tok!r}")

            sizing_tbl = doc.get("sizing") or {}
            if not isinstance(sizing_tbl, dict):
                raise ValueError(f"{path}: [sizing] must be a table")
            est_mb = sizing_tbl.get("estimated_mb", 0)
            if not _is_strict_int(est_mb) or est_mb < 0:
                raise ValueError(f"{path}: sizing.estimated_mb must be non-negative int")

            self.blocks[bid] = BlockSpec(
                id=bid,
                category=category,
                summary=summary,
                uefi_component_id=uefi_cid,
                uefi_default=uefi_default,
                uefi_order=uefi_order,
                substrates=substrates,
                min_kernel_abi=min_abi,
                requires=requires,
                recommends=recommends,
                conflicts=conflicts,
                provides=provides,
                packages=packages_by_sub,
                files=tuple(managed_files),
                services_enable=services_enable,
                cmdline_append=cmdline_append,
                estimated_mb=est_mb,
                source_path=path,
            )

        if len(seen_uefi_ids) > MAX_BOOT_COMPONENTS:
            raise ValueError(
                f"registry declares {len(seen_uefi_ids)} UEFI components, exceeding MAX_BOOT_COMPONENTS={MAX_BOOT_COMPONENTS}"
            )

        # Cross-reference validation across blocks.
        for bid, blk in self.blocks.items():
            for dep in (*blk.requires, *blk.recommends, *blk.conflicts):
                if dep not in self.blocks:
                    raise ValueError(f"{blk.source_path}: unknown referenced block {dep!r}")
                if dep == bid:
                    raise ValueError(f"{blk.source_path}: block {bid!r} cannot reference itself")
            for mf in blk.files:
                for cond_bid in (*mf.when_blocks, *mf.unless_blocks):
                    if cond_bid not in self.blocks:
                        raise ValueError(
                            f"{blk.source_path}: [[files]] for {mf.target!r} references unknown block {cond_bid!r}"
                        )

        # Validate acyclic `requires` graph across all blocks.
        state: dict[str, int] = {}

        def _visit(node: str, stack: list[str]) -> None:
            st = state.get(node, 0)
            if st == 2:
                return
            if st == 1:
                cycle = " -> ".join(stack[stack.index(node) :] + [node])
                raise ValueError(f"cyclic block requires dependency detected: {cycle}")
            state[node] = 1
            for req in self.blocks[node].requires:
                _visit(req, stack + [req])
            state[node] = 2

        for bid in sorted(self.blocks):
            _visit(bid, [bid])

    def _load_presets(self) -> None:
        preset_dir = self.distro_dir / "presets"
        if not preset_dir.is_dir():
            raise FileNotFoundError(f"missing presets directory: {preset_dir}")
        for path in sorted(preset_dir.glob("*.toml")):
            self.presets[path.stem] = path

    def uefi_components(self) -> list[tuple[str, str, bool]]:
        """Return ordered `(uefi_component_id, summary, default_on)` for `build_live_iso.py`."""
        comps = [b for b in self.blocks.values() if b.uefi_component_id is not None]
        comps.sort(key=lambda b: (b.uefi_order, b.uefi_component_id or ""))
        if len(comps) > MAX_BOOT_COMPONENTS:
            raise ValueError(f"UEFI component count {len(comps)} exceeds {MAX_BOOT_COMPONENTS}")
        return [(b.uefi_component_id or "", b.summary, b.uefi_default) for b in comps]

    def _load_config_with_extends(self, config_path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
        resolved_path = config_path.resolve()
        visited = set() if seen is None else set(seen)
        if resolved_path in visited:
            raise ValueError(f"cyclic extends reference detected at {config_path}")
        visited.add(resolved_path)

        doc = tomllib.loads(resolved_path.read_text(encoding="utf-8"))
        _require_schema_v1(doc, resolved_path)

        meta = doc.get("meta")
        if not isinstance(meta, dict):
            raise ValueError(f"{resolved_path}: missing [meta] table")
        extends = meta.get("extends")
        if not extends:
            return doc

        if not isinstance(extends, str) or "\\" in extends or extends.startswith("/"):
            raise ValueError(f"{resolved_path}: invalid meta.extends path {extends!r}")
        parent_path = (self.distro_dir / extends).resolve()
        try:
            parent_path.relative_to(self.distro_dir)
        except ValueError as exc:
            raise ValueError(f"{resolved_path}: meta.extends escapes distro dir: {extends!r}") from exc
        if not parent_path.is_file():
            raise FileNotFoundError(f"{resolved_path}: meta.extends target not found: {parent_path}")

        parent = self._load_config_with_extends(parent_path, visited)
        merged: dict[str, Any] = {"schema_version": 1}
        for section in ("meta", "kernel", "userspace", "image", "system"):
            p_sec = _require_optional_table(parent, section, parent_path)
            c_sec = _require_optional_table(doc, section, resolved_path)
            merged_sec = _deep_merge_dicts(p_sec, c_sec)
            if section == "meta":
                merged_sec.pop("extends", None)
            if merged_sec:
                merged[section] = merged_sec

        # Merge [blocks]: child `enable` re-enables blocks disabled in parent;
        # child `disable` disables blocks enabled in parent.
        p_blk = _require_optional_table(parent, "blocks", parent_path)
        c_blk = _require_optional_table(doc, "blocks", resolved_path)
        p_enable = _require_str_list(p_blk, "enable", parent_path)
        c_enable = _require_str_list(c_blk, "enable", resolved_path)
        p_disable = _require_str_list(p_blk, "disable", parent_path)
        c_disable = _require_str_list(c_blk, "disable", resolved_path)
        c_enable_set = set(c_enable)
        c_disable_set = set(c_disable)
        enable_merged: list[str] = []
        for bid in (*p_enable, *c_enable):
            if bid not in enable_merged:
                enable_merged.append(bid)
        disable_merged = list(
            dict.fromkeys(
                (
                    *(bid for bid in p_disable if bid not in c_enable_set or bid in c_disable_set),
                    *c_disable,
                )
            )
        )
        merged["blocks"] = {"enable": enable_merged, "disable": disable_merged}

        # Merge [packages] (extra_install, exclude, and pin).
        p_pkg = _require_optional_table(parent, "packages", parent_path)
        c_pkg = _require_optional_table(doc, "packages", resolved_path)
        extra_merged = list(
            dict.fromkeys(
                (
                    *_require_str_list(p_pkg, "extra_install", parent_path),
                    *_require_str_list(c_pkg, "extra_install", resolved_path),
                )
            )
        )
        excl_merged = list(
            dict.fromkeys(
                (
                    *_require_str_list(p_pkg, "exclude", parent_path),
                    *_require_str_list(c_pkg, "exclude", resolved_path),
                )
            )
        )
        p_pin = _require_optional_table(p_pkg, "pin", parent_path)
        c_pin = _require_optional_table(c_pkg, "pin", resolved_path)
        pin_merged = _deep_merge_dicts(p_pin, c_pin)
        if extra_merged or excl_merged or pin_merged:
            pkg_out: dict[str, Any] = {
                "extra_install": extra_merged,
                "exclude": excl_merged,
            }
            if pin_merged:
                pkg_out["pin"] = pin_merged
            merged["packages"] = pkg_out

        return merged

    def resolve_preset(self, preset_name: str, *, kernel_abi_level: int = DEFAULT_KERNEL_ABI_LEVEL) -> ResolvedProfile:
        if preset_name not in self.presets:
            raise KeyError(f"unknown preset {preset_name!r} (available: {sorted(self.presets)})")
        return self.resolve_config(self.presets[preset_name], kernel_abi_level=kernel_abi_level)

    def resolve_config(
        self,
        config_path: Path,
        *,
        kernel_abi_level: int = DEFAULT_KERNEL_ABI_LEVEL,
    ) -> ResolvedProfile:
        doc = self._load_config_with_extends(config_path)
        meta = _require_optional_table(doc, "meta", config_path)
        kernel_tbl = _require_optional_table(doc, "kernel", config_path)
        us_tbl = _require_optional_table(doc, "userspace", config_path)
        blk_tbl = _require_optional_table(doc, "blocks", config_path)
        pkg_tbl = _require_optional_table(doc, "packages", config_path)
        img_tbl = _require_optional_table(doc, "image", config_path)
        sys_tbl = _require_optional_table(doc, "system", config_path)

        name = _require_str(meta, "name", config_path)
        if not PRESET_NAME_RE.fullmatch(name):
            raise ValueError(f"{config_path}: invalid meta.name {name!r}")
        raw_display = meta.get("display_name")
        if raw_display is not None and (not isinstance(raw_display, str) or not raw_display.strip()):
            raise ValueError(f"{config_path}: meta.display_name must be a non-empty string")
        display_name = raw_display if raw_display is not None else name
        edition_slug = meta.get("edition_slug")
        if edition_slug is not None and (not isinstance(edition_slug, str) or not edition_slug):
            raise ValueError(f"{config_path}: meta.edition_slug must be non-empty string")

        k_channel = kernel_tbl.get("channel", "rolling")
        if k_channel not in VALID_KERNEL_CHANNELS:
            raise ValueError(f"{config_path}: invalid kernel.channel {k_channel!r}")
        keep_gens = kernel_tbl.get("keep_generations", 5)
        if not _is_strict_int(keep_gens) or not (1 <= keep_gens <= 16):
            raise ValueError(f"{config_path}: kernel.keep_generations must be 1..=16")
        auto_rb = kernel_tbl.get("auto_rollback", True)
        if not isinstance(auto_rb, bool):
            raise ValueError(f"{config_path}: kernel.auto_rollback must be bool")
        boot_tries = kernel_tbl.get("boot_tries", 3)
        if not _is_strict_int(boot_tries) or not (1 <= boot_tries <= 9):
            raise ValueError(f"{config_path}: kernel.boot_tries must be 1..=9")
        confirm_mode = kernel_tbl.get("confirm_mode", "auto")
        if confirm_mode not in VALID_CONFIRM_MODES:
            raise ValueError(f"{config_path}: invalid kernel.confirm_mode {confirm_mode!r}")
        gui_grace = kernel_tbl.get("gui_confirm_grace_secs")
        if gui_grace is not None and (not _is_strict_int(gui_grace) or not (0 <= gui_grace <= 60)):
            raise ValueError(f"{config_path}: kernel.gui_confirm_grace_secs must be integer 0..=60")

        sub_id = _require_str(us_tbl, "substrate", config_path)
        if sub_id not in self.substrates:
            raise ValueError(f"{config_path}: unknown userspace.substrate {sub_id!r}")
        substrate = self.substrates[sub_id]
        us_channel = us_tbl.get("channel", "verified")
        if us_channel not in VALID_USERSPACE_CHANNELS:
            raise ValueError(f"{config_path}: invalid userspace.channel {us_channel!r}")
        recommends = us_tbl.get("recommends", False)
        if not isinstance(recommends, bool):
            raise ValueError(f"{config_path}: userspace.recommends must be bool")

        enable_raw = _require_str_list(blk_tbl, "enable", config_path, default_empty=False)
        disable_set = set(_require_str_list(blk_tbl, "disable", config_path))
        for bid in (*enable_raw, *disable_set):
            if bid not in self.blocks:
                raise ValueError(f"{config_path}: unknown block {bid!r}")

        roots = [bid for bid in enable_raw if bid not in disable_set]
        if not roots:
            raise ValueError(f"{config_path}: no enabled blocks remain after applying disable list")

        # Deterministic topological expansion of `requires` first so explicit blocks
        # and hard dependencies are validated strictly before optional `recommends`.
        resolved_order: list[str] = []
        visited: set[str] = set()

        def _expand_required(bid: str, via_require: bool) -> None:
            if bid in visited:
                return
            if bid in disable_set:
                if via_require:
                    raise ValueError(
                        f"{config_path}: block {bid!r} is disabled but required by another enabled block"
                    )
                return
            blk = self.blocks[bid]
            if substrate.id not in blk.substrates:
                raise ValueError(
                    f"{config_path}: block {bid!r} does not support substrate {substrate.id!r}"
                )
            if blk.min_kernel_abi > kernel_abi_level:
                raise ValueError(
                    f"{config_path}: block {bid!r} requires min_kernel_abi={blk.min_kernel_abi}, "
                    f"exceeding target kernel_abi_level={kernel_abi_level}"
                )
            for req in blk.requires:
                _expand_required(req, via_require=True)
            visited.add(bid)
            resolved_order.append(bid)

        for bid in roots:
            _expand_required(bid, via_require=False)

        resolved_set = set(resolved_order)
        for bid in resolved_order:
            blk = self.blocks[bid]
            for conf in blk.conflicts:
                if conf in resolved_set:
                    raise ValueError(
                        f"{config_path}: conflicting blocks enabled together: {bid!r} conflicts with {conf!r}"
                    )

        # Optional `recommends` closure: only include recommended blocks whose full
        # transitive `requires` closure is compatible, non-disabled, and conflict-free.
        if recommends:
            def _collect_rec_closure(bid: str, seen_local: set[str], out: list[str]) -> bool:
                if bid in visited or bid in seen_local:
                    return True
                if bid in disable_set:
                    return False
                blk = self.blocks[bid]
                if substrate.id not in blk.substrates or blk.min_kernel_abi > kernel_abi_level:
                    return False
                seen_local.add(bid)
                for req in blk.requires:
                    if not _collect_rec_closure(req, seen_local, out):
                        return False
                out.append(bid)
                return True

            idx = 0
            while idx < len(resolved_order):
                cur_blk = self.blocks[resolved_order[idx]]
                idx += 1
                for rec in cur_blk.recommends:
                    if rec in visited:
                        continue
                    closure: list[str] = []
                    if not _collect_rec_closure(rec, set(), closure):
                        continue
                    candidate_set = resolved_set | set(closure)
                    has_conflict = False
                    for c_bid in closure:
                        c_blk = self.blocks[c_bid]
                        if any(conf in candidate_set for conf in c_blk.conflicts):
                            has_conflict = True
                            break
                    if not has_conflict:
                        for existing in resolved_set:
                            if any(conf in closure for conf in self.blocks[existing].conflicts):
                                has_conflict = True
                                break
                    if has_conflict:
                        continue
                    for c_bid in closure:
                        if c_bid not in visited:
                            visited.add(c_bid)
                            resolved_set.add(c_bid)
                            resolved_order.append(c_bid)

        # Package resolution (preserving deterministic order + tracking `requested_by`).
        extra_install = _require_str_list(pkg_tbl, "extra_install", config_path)
        profile_exclude_tuple = _require_str_list(pkg_tbl, "exclude", config_path)
        profile_exclude = set(profile_exclude_tuple)
        excluded = set(substrate.exclude_packages) | profile_exclude
        for bid in resolved_order:
            bp = self.blocks[bid].packages.get(substrate.id)
            if bp:
                excluded.update(bp.exclude)

        pkg_order: list[str] = []
        pkg_requesters: dict[str, list[str]] = {}
        pkg_pins: dict[str, str] = {}

        def _add_pkg(pkg_name: str, requester: str) -> None:
            if pkg_name in excluded:
                return
            if pkg_name not in pkg_requesters:
                pkg_order.append(pkg_name)
                pkg_requesters[pkg_name] = [requester]
            elif requester not in pkg_requesters[pkg_name]:
                pkg_requesters[pkg_name].append(requester)

        for bid in resolved_order:
            bp = self.blocks[bid].packages.get(substrate.id)
            if not bp:
                continue
            for p in bp.install:
                _add_pkg(p, bid)
            for p, ver in bp.pin.items():
                if p in pkg_pins and pkg_pins[p] != ver:
                    raise ValueError(
                        f"{config_path}: conflicting version pins for {p!r}: {pkg_pins[p]!r} vs {ver!r}"
                    )
                pkg_pins[p] = ver

        for p in extra_install:
            _add_pkg(p, "system.extra")

        raw_profile_pins = _require_optional_table(pkg_tbl, "pin", config_path)
        profile_pins: dict[str, str] = {}
        for p, ver in raw_profile_pins.items():
            if (
                not isinstance(p, str)
                or not p
                or p.startswith("-")
                or not all(ch.isalnum() or ch in ".+_-" for ch in p)
            ):
                raise ValueError(f"{config_path}: invalid pinned package name {p!r}")
            if not isinstance(ver, str) or not ver or any(ch.isspace() or ord(ch) < 32 for ch in ver):
                raise ValueError(f"{config_path}: [packages.pin] version for {p!r} must be a non-empty string without whitespace")
            if p in pkg_pins and pkg_pins[p] != ver:
                raise ValueError(
                    f"{config_path}: conflicting version pins for {p!r}: {pkg_pins[p]!r} vs {ver!r}"
                )
            pkg_pins[p] = ver
            profile_pins[p] = ver

        # Managed overlay files (filter by substrate + when/unless block predicates).
        managed_files: list[ManagedFileSpec] = []
        target_owners: dict[str, str] = {}
        for bid in resolved_order:
            for mf in self.blocks[bid].files:
                if mf.substrates and substrate.id not in mf.substrates:
                    continue
                if mf.when_blocks and not all(b in resolved_set for b in mf.when_blocks):
                    continue
                if mf.unless_blocks and any(b in resolved_set for b in mf.unless_blocks):
                    continue
                if mf.target in target_owners:
                    raise ValueError(
                        f"{config_path}: conflicting managed file target {mf.target!r} "
                        f"claimed by both {target_owners[mf.target]!r} and {bid!r}"
                    )
                target_owners[mf.target] = bid
                managed_files.append(mf)

        # Services & boot cmdline tokens.
        services: list[str] = []
        cmdline_tokens: list[str] = []
        for bid in resolved_order:
            blk = self.blocks[bid]
            for svc in blk.services_enable:
                if svc not in services:
                    services.append(svc)
            for tok in blk.cmdline_append:
                if tok not in cmdline_tokens:
                    cmdline_tokens.append(tok)

        appended_len = len((" " + " ".join(cmdline_tokens)).encode("utf-8")) if cmdline_tokens else 0
        if _TYPICAL_BASE_CMDLINE_RESERVE + appended_len > MAX_CMDLINE_BYTES:
            raise ValueError(
                f"{config_path}: combined boot.cmdline_append ({appended_len} bytes) exceeds 256-byte BootInfo budget"
            )

        # Image sizing.
        esp_size_mb = img_tbl.get("esp_size_mb", 256)
        if not _is_strict_int(esp_size_mb) or esp_size_mb < MIN_ESP_MB:
            raise ValueError(f"{config_path}: image.esp_size_mb must be >= {MIN_ESP_MB}, got {esp_size_mb!r}")
        raw_root_mb = img_tbl.get("root_size_mb", "auto")
        if raw_root_mb == "auto":
            est_sum = sum(self.blocks[bid].estimated_mb for bid in resolved_order)
            root_size_mb = max(MIN_ROOT_MB, math.ceil(est_sum * 1.35))
        elif _is_strict_int(raw_root_mb) and raw_root_mb >= MIN_ROOT_MB:
            root_size_mb = raw_root_mb
        else:
            raise ValueError(f"{config_path}: image.root_size_mb must be 'auto' or int >= {MIN_ROOT_MB}")

        image_outputs = _require_str_list(img_tbl, "outputs", config_path)
        raw_menu_label = img_tbl.get("boot_menu_label")
        if raw_menu_label is not None and (not isinstance(raw_menu_label, str) or not raw_menu_label.strip()):
            raise ValueError(f"{config_path}: image.boot_menu_label must be a non-empty string")
        boot_menu_label = raw_menu_label if raw_menu_label is not None else display_name

        return ResolvedProfile(
            name=name,
            display_name=display_name,
            edition_slug=edition_slug,
            substrate=substrate,
            kernel_channel=k_channel,
            keep_generations=keep_gens,
            auto_rollback=auto_rb,
            boot_tries=boot_tries,
            confirm_mode=confirm_mode,
            userspace_channel=us_channel,
            recommends=recommends,
            resolved_blocks=tuple(resolved_order),
            disabled_blocks=tuple(sorted(disable_set)),
            packages=tuple(pkg_order),
            package_requesters={k: tuple(v) for k, v in pkg_requesters.items()},
            package_pins=pkg_pins,
            excluded_packages=frozenset(excluded),
            managed_files=tuple(managed_files),
            enabled_services=tuple(services),
            cmdline_append=tuple(cmdline_tokens),
            esp_size_mb=esp_size_mb,
            root_size_mb=root_size_mb,
            image_outputs=image_outputs,
            boot_menu_label=boot_menu_label,
            extra_install=extra_install,
            profile_exclude=profile_exclude_tuple,
            system_section=dict(sys_tbl),
            gui_confirm_grace_secs=gui_grace,
            profile_pins=profile_pins,
        )

    def validate_all(self) -> dict[str, ResolvedProfile]:
        """Validate every substrate, block, overlay, and preset in the registry."""
        results: dict[str, ResolvedProfile] = {}
        for pname in sorted(self.presets):
            results[pname] = self.resolve_preset(pname)
        return results


_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _format_toml_key(key: str) -> str:
    return key if _BARE_TOML_KEY_RE.fullmatch(key) else json.dumps(key)


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(x) for x in val) + "]"
    raise TypeError(f"unsupported TOML scalar/array value: {val!r}")


def _emit_toml_table(lines: list[str], header: list[str], table: dict[str, Any]) -> None:
    scalars = [(k, v) for k, v in table.items() if not isinstance(v, dict)]
    subtables = [(k, v) for k, v in table.items() if isinstance(v, dict)]
    if scalars or not subtables:
        lines.extend(["", "[" + ".".join(_format_toml_key(h) for h in header) + "]"])
        for k, v in scalars:
            lines.append(f"{_format_toml_key(k)} = {_format_toml_value(v)}")
    for k, v in subtables:
        _emit_toml_table(lines, [*header, k], v)


def render_system_toml(
    profile: ResolvedProfile,
    *,
    keep_generations: int | None = None,
) -> str:
    """Render a self-contained `/etc/nilix/system.toml` (stripping `[image]`)."""
    if keep_generations is not None and (not _is_strict_int(keep_generations) or not (1 <= keep_generations <= 16)):
        raise ValueError(f"keep_generations must be 1..=16, got {keep_generations!r}")
    lines = [
        "# Nilix OS Declarative System Configuration (generated from distro/ registry)",
        "schema_version = 1",
        "",
        "[meta]",
        f"name = {json.dumps(profile.name)}",
        f"display_name = {json.dumps(profile.display_name)}",
        "",
        "[kernel]",
        f"channel = {json.dumps(profile.kernel_channel)}",
    ]
    if keep_generations is not None:
        lines.append(f"keep_generations = {keep_generations}")
    else:
        lines.append("# keep_generations is derived dynamically from the installed ESP capacity")
    lines.extend(
        [
            f"auto_rollback = {'true' if profile.auto_rollback else 'false'}",
            f"boot_tries = {profile.boot_tries}",
            f"confirm_mode = {json.dumps(profile.confirm_mode)}",
        ]
    )
    if profile.gui_confirm_grace_secs is not None:
        lines.append(f"gui_confirm_grace_secs = {profile.gui_confirm_grace_secs}")
    lines.extend(
        [
            "",
            "[userspace]",
            f"substrate = {json.dumps(profile.substrate.id)}",
            f"channel = {json.dumps(profile.userspace_channel)}",
            f"recommends = {'true' if profile.recommends else 'false'}",
            "",
            "[blocks]",
            "enable = [",
        ]
    )
    for bid in profile.resolved_blocks:
        lines.append(f"    {json.dumps(bid)},")
    if profile.disabled_blocks:
        lines.extend(["]", "disable = ["])
        for bid in profile.disabled_blocks:
            lines.append(f"    {json.dumps(bid)},")
        lines.append("]")
    else:
        lines.extend(["]", "disable = []"])

    if profile.extra_install or profile.profile_exclude:
        lines.extend(["", "[packages]", "extra_install = ["])
        for pkg in profile.extra_install:
            lines.append(f"    {json.dumps(pkg)},")
        lines.extend(["]", "exclude = ["])
        for pkg in profile.profile_exclude:
            lines.append(f"    {json.dumps(pkg)},")
        lines.append("]")

    if profile.profile_pins:
        lines.extend(["", "[packages.pin]"])
        for pkg, ver in sorted(profile.profile_pins.items()):
            lines.append(f"{_format_toml_key(pkg)} = {json.dumps(ver)}")

    if profile.system_section:
        _emit_toml_table(lines, ["system"], profile.system_section)

    return "\n".join(lines) + "\n"


def build_lockfile(
    profile: ResolvedProfile,
    *,
    profile_id: str = "p0001",
    build_epoch: int = 1765843200,
    kernel_generation_id: str = "g0001",
    kernel_version: str = "0.0.0-dev",
    kernel_sha256: str = "",
    kernel_abi_level: int = DEFAULT_KERNEL_ABI_LEVEL,
    resolved_packages: list[dict[str, Any]] | None = None,
    keep_generations: int | None = None,
    source_config_bytes: bytes | None = None,
    snapshot: str | None = None,
) -> dict[str, Any]:
    """Generate deterministic `system.lock.json` matching RFC §4.5."""
    if not PROFILE_ID_RE.fullmatch(profile_id):
        raise ValueError(f"invalid profile_id {profile_id!r} (expected e.g. 'p0001')")
    created_at = datetime.fromtimestamp(build_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if source_config_bytes is not None:
        src_sha = _sha256_bytes(source_config_bytes)
    else:
        sys_toml = render_system_toml(profile, keep_generations=keep_generations)
        src_sha = _sha256_bytes(sys_toml.encode("utf-8"))

    if resolved_packages is not None:
        if profile.package_pins:
            resolved_versions: dict[str, set[str]] = {}
            for entry in resolved_packages:
                pname = str(entry.get("name", ""))
                pver = str(entry.get("version", ""))
                if pname:
                    resolved_versions.setdefault(pname, set()).add(pver)
            for pinned_pkg, expected_ver in sorted(profile.package_pins.items()):
                if pinned_pkg in profile.excluded_packages:
                    continue
                actual_vers = resolved_versions.get(pinned_pkg)
                if not actual_vers:
                    raise ValueError(
                        f"pinned package {pinned_pkg!r} (expected version {expected_ver!r}) "
                        "is missing from resolved packages"
                    )
                if actual_vers != {expected_ver}:
                    raise ValueError(
                        f"pinned package {pinned_pkg!r} version mismatch: "
                        f"expected {expected_ver!r}, got {sorted(actual_vers)!r}"
                    )
        packages_list = []
        for entry in sorted(
            resolved_packages,
            key=lambda p: (str(p.get("name", "")), str(p.get("version", ""))),
        ):
            item = dict(entry)
            pname = str(item.get("name", ""))
            if pname in profile.package_pins and "pinned_version" not in item:
                item["pinned_version"] = profile.package_pins[pname]
            packages_list.append(item)
    else:
        packages_list = []
        for pkg in profile.packages:
            entry: dict[str, Any] = {
                "name": pkg,
                "version": profile.package_pins.get(pkg, "unpinned"),
                "arch": profile.substrate.arch,
                "requested_by": list(profile.package_requesters.get(pkg, ())),
            }
            if pkg in profile.package_pins:
                entry["pinned_version"] = profile.package_pins[pkg]
            packages_list.append(entry)

    managed_files_list = [
        {
            "target": mf.target,
            "source": mf.source,
            "sha256": mf.sha256,
            "mode": mf.mode,
            "strategy": mf.strategy,
            "owner_block": mf.owner_block,
        }
        for mf in profile.managed_files
    ]

    default_snapshot = (
        profile.substrate.verified_snapshot
        if profile.substrate.index_sha256 is not None
        else f"unpinned:{profile.substrate.suite}/{profile.substrate.arch}"
    )
    return {
        "schema_version": 1,
        "profile_id": profile_id,
        "created_at": created_at,
        "source_config_sha256": src_sha,
        "kernel": {
            "generation_id": kernel_generation_id,
            "channel": profile.kernel_channel,
            "version": kernel_version,
            "kernel_sha256": kernel_sha256,
            "kernel_abi_level": kernel_abi_level,
        },
        "userspace": {
            "substrate": profile.substrate.id,
            "channel": profile.userspace_channel,
            "snapshot": snapshot if snapshot is not None else default_snapshot,
            "resolved_blocks": list(profile.resolved_blocks),
            "packages": packages_list,
            "managed_files": managed_files_list,
            "enabled_services": list(profile.enabled_services),
        },
    }


def resolve_active_display_launcher(profile: ResolvedProfile) -> str | None:
    """Return the active display session launcher for `profile`, or `None` for CLI-only."""
    blocks = set(profile.resolved_blocks)
    if "desktop.gnome" in blocks:
        return "/usr/bin/start-gnome-nilix"
    if "desktop.kde" in blocks:
        return "/usr/bin/start-kde-nilix"
    if "display.wayland" in blocks:
        return "/usr/bin/start-weston-nilix"
    if "display.x11" in blocks:
        return "/usr/bin/startx-nilix"
    return None


def _registry_dir(root: Path, rel: Path) -> Path:
    """Check every existing ancestor before creating any missing directory."""
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"unsafe registry directory: {rel}")
    directory = root
    for part in rel.parts:
        directory = directory / part
        if directory.is_symlink():
            try:
                directory = directory.resolve(strict=True)
                directory.relative_to(root)
            except (ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"unsafe symlink in rootfs directory: {rel}") from exc
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_display_launcher_state(rootfs: Path, profile: ResolvedProfile) -> None:
    """Write `/etc/nilix/display-launcher` matching `profile` for `boot-script.sh`."""
    dst = _registry_dir(rootfs.resolve(), Path("etc/nilix")) / "display-launcher"
    launcher = resolve_active_display_launcher(profile)
    dst.unlink(missing_ok=True)
    dst.write_text(f"{launcher}\n" if launcher else "", encoding="utf-8")
    os.chmod(dst, 0o644)


def install_managed_files(rootfs: Path, profile: ResolvedProfile) -> None:
    """Install every declared overlay file in `profile.managed_files` with its declared mode."""
    root_resolved = rootfs.resolve()
    for mf in profile.managed_files:
        rel = Path(mf.target.lstrip("/"))
        dst = _registry_dir(root_resolved, rel.parent) / rel.name
        if mf.strategy == "create-only" and os.path.lexists(dst):
            continue
        dst.unlink(missing_ok=True)
        dst.write_bytes(mf.source_abs.read_bytes())
        os.chmod(dst, int(mf.mode, 8))
    write_display_launcher_state(rootfs, profile)


def stage_registry_tree(
    rootfs: Path,
    distro_dir: Path = DEFAULT_DISTRO_DIR,
    dst_rel: str = "usr/share/nilix/registry",
) -> None:
    """Install a self-contained registry including substrate trust keys into `rootfs`."""
    src_root = distro_dir.resolve()
    root_resolved = rootfs.resolve()
    base_rel = Path(dst_rel.lstrip("/"))
    dst_base = _registry_dir(root_resolved, base_rel)
    os.chmod(dst_base, 0o755)

    for subdir in ("substrates", "blocks", "overlays", "presets", "keys/upstream"):
        src_sub = src_root / subdir
        if not src_sub.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(src_sub, followlinks=False):
            dirnames.sort()
            filenames.sort()
            rel_dir = Path(dirpath).relative_to(src_root)
            out_dir = _registry_dir(root_resolved, base_rel / rel_dir)
            os.chmod(out_dir, 0o755)
            for fname in filenames:
                src_file = Path(dirpath) / fname
                if src_file.is_symlink() or not src_file.is_file():
                    continue
                out_file = out_dir / fname
                out_file.unlink(missing_ok=True)
                out_file.write_bytes(src_file.read_bytes())
                src_mode = src_file.stat().st_mode & 0o777
                os.chmod(out_file, 0o755 if (src_mode & 0o111) else 0o644)


def seed_declarative_profile(
    rootfs: Path,
    profile: ResolvedProfile,
    *,
    build_epoch: int,
    kernel_version: str,
    kernel_sha256: str,
    resolved_packages: list[dict[str, Any]] | None = None,
    keep_generations: int | None = None,
    profile_id: str = "p0001",
    snapshot: str | None = None,
) -> dict[str, Any]:
    """Write `/etc/nilix/system.toml` and `/var/lib/nilix/profiles/p0001/system.lock.json` into `rootfs`."""
    if not PROFILE_ID_RE.fullmatch(profile_id):
        raise ValueError(f"invalid profile_id {profile_id!r} (expected e.g. 'p0001')")
    lock_doc = build_lockfile(
        profile,
        profile_id=profile_id,
        build_epoch=build_epoch,
        kernel_version=kernel_version,
        kernel_sha256=kernel_sha256,
        resolved_packages=resolved_packages,
        keep_generations=keep_generations,
        snapshot=snapshot,
    )
    root_resolved = rootfs.resolve()
    etc_nilix = _registry_dir(root_resolved, Path("etc/nilix"))
    os.chmod(etc_nilix, 0o755)
    sys_toml = render_system_toml(profile, keep_generations=keep_generations)
    sys_toml_path = etc_nilix / "system.toml"
    sys_toml_path.unlink(missing_ok=True)
    sys_toml_path.write_text(sys_toml, encoding="utf-8")
    os.chmod(sys_toml_path, 0o644)

    profiles_rel = Path("var/lib/nilix/profiles")
    profiles_root = _registry_dir(root_resolved, profiles_rel)
    prof_dir = _registry_dir(root_resolved, profiles_rel / profile_id)
    os.chmod(profiles_root, 0o755)
    os.chmod(prof_dir, 0o755)

    snap_toml_path = prof_dir / "system.toml"
    snap_toml_path.unlink(missing_ok=True)
    snap_toml_path.write_text(sys_toml, encoding="utf-8")
    os.chmod(snap_toml_path, 0o644)

    lock_path = prof_dir / "system.lock.json"
    lock_path.unlink(missing_ok=True)
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    os.chmod(lock_path, 0o644)

    cur_link = profiles_root / "current"
    if cur_link.is_symlink() or cur_link.exists():
        cur_link.unlink()
    os.symlink(profile_id, cur_link)
    return lock_doc


def _cmd_validate(args: argparse.Namespace) -> int:
    reg = DistroRegistry(Path(args.distro_dir))
    resolved = reg.validate_all()
    summary = {
        "status": "ok",
        "substrates": sorted(reg.substrates),
        "blocks": len(reg.blocks),
        "uefi_components": [cid for cid, _, _ in reg.uefi_components()],
        "presets": {
            k: {
                "substrate": v.substrate.id,
                "blocks": list(v.resolved_blocks),
                "package_count": len(v.packages),
                "root_size_mb": v.root_size_mb,
                "esp_size_mb": v.esp_size_mb,
            }
            for k, v in resolved.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def _resolve_target(reg: DistroRegistry, target: str, kernel_abi: int) -> ResolvedProfile:
    p = Path(target)
    if p.is_file():
        return reg.resolve_config(p, kernel_abi_level=kernel_abi)
    return reg.resolve_preset(target, kernel_abi_level=kernel_abi)


def _cmd_resolve(args: argparse.Namespace) -> int:
    reg = DistroRegistry(Path(args.distro_dir))
    prof = _resolve_target(reg, args.target, args.kernel_abi)
    print(
        json.dumps(
            {
                "name": prof.name,
                "substrate": prof.substrate.id,
                "kernel_channel": prof.kernel_channel,
                "userspace_channel": prof.userspace_channel,
                "resolved_blocks": list(prof.resolved_blocks),
                "packages": list(prof.packages),
                "managed_files": [
                    {"target": f.target, "source": f.source, "mode": f.mode, "sha256": f.sha256}
                    for f in prof.managed_files
                ],
                "enabled_services": list(prof.enabled_services),
                "cmdline_append": list(prof.cmdline_append),
                "esp_size_mb": prof.esp_size_mb,
                "root_size_mb": prof.root_size_mb,
            },
            indent=2,
        )
    )
    return 0


def _cmd_lock(args: argparse.Namespace) -> int:
    reg = DistroRegistry(Path(args.distro_dir))
    target_path = Path(args.target)
    if target_path.is_file():
        prof = reg.resolve_config(target_path, kernel_abi_level=args.kernel_abi)
        src_bytes: bytes | None = target_path.read_bytes()
    else:
        prof = reg.resolve_preset(args.target, kernel_abi_level=args.kernel_abi)
        src_bytes = None
    lock_doc = build_lockfile(
        prof,
        profile_id=args.profile_id,
        build_epoch=args.epoch,
        kernel_version=args.kernel_version,
        kernel_sha256=args.kernel_sha256,
        kernel_abi_level=args.kernel_abi,
        source_config_bytes=src_bytes,
    )
    out_text = json.dumps(lock_doc, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)
    return 0


def _cmd_uefi_components(args: argparse.Namespace) -> int:
    reg = DistroRegistry(Path(args.distro_dir))
    for cid, summary, default_on in reg.uefi_components():
        suffix = " [default]" if default_on else ""
        print(f"component {cid} {summary}{suffix}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Nilix declarative distro block registry & lockfile CLI")
    p.add_argument("--distro-dir", default=str(DEFAULT_DISTRO_DIR))
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="Validate all substrates, blocks, overlays, and presets")
    v.set_defaults(func=_cmd_validate)

    r = sub.add_parser("resolve", help="Resolve a preset name or system.toml file")
    r.add_argument("target")
    r.add_argument("--kernel-abi", type=int, default=DEFAULT_KERNEL_ABI_LEVEL)
    r.set_defaults(func=_cmd_resolve)

    lk = sub.add_parser("lock", help="Generate deterministic system.lock.json")
    lk.add_argument("target")
    lk.add_argument("--out", default=None)
    lk.add_argument("--profile-id", default="p0001")
    lk.add_argument("--epoch", type=int, default=1765843200)
    lk.add_argument("--kernel-version", default="1.5.0-dev")
    lk.add_argument("--kernel-sha256", default="")
    lk.add_argument("--kernel-abi", type=int, default=DEFAULT_KERNEL_ABI_LEVEL)
    lk.set_defaults(func=_cmd_lock)

    uc = sub.add_parser("uefi-components", help="Emit UEFI bootloader component lines")
    uc.set_defaults(func=_cmd_uefi_components)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"registry error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
