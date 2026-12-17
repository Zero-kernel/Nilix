#!/usr/bin/env python3
r"""Nilix P3 Declarative Userspace Blocks & Profile Rollback Gate.

Exercises the real compiled `nilixctl` binary against the repository's real
`distro/` registry on a staged `glibc-base` rootfs + ESP:
  1. Stages `glibc-base` declarative profile (`p0001`), `/usr/share/nilix/registry`,
     `/var/lib/nilix/generations/index.json`, and `\loader\nilix.cfg`.
  2. Verifies `nilixctl block list` / `info` and `nilixctl apply --dry-run`
     (ensuring zero disk mutations).
  3. Runs `nilixctl block add display.wayland --no-pkg`: verifies `p0002`,
     minimal `weston.ini` installed with matching SHA-256, and `nilix.gui=1`
     appended to both `generations/index.json` and ESP `loader/nilix.cfg`.
  4. Runs `nilixctl block add desktop.apps --no-pkg`: verifies `p0003`,
     `weston.ini` upgraded to polished variant, and `/usr/bin/firefox-nilix`
     installed with mode `0755`.
  5. Simulates user customization of `/etc/xdg/weston/weston.ini`: verifies
     `nilixctl profile status` reports drift (`modified`), and
     `nilixctl block rm desktop.apps --no-pkg` preserves user edits
     (`if-unmodified`) while removing `/usr/bin/firefox-nilix` (`overwrite`).
  6. Verifies conflicting `desktop.gnome` + `desktop.kde` addition is rejected
     cleanly without modifying `/etc/nilix/system.toml`.
  7. Runs `nilixctl profile diff p0001 p0002` and `nilixctl profile rollback p0001 --no-pkg`:
     verifies CLI-only state restored (`nilix.gui=1` removed from ESP `loader/nilix.cfg`,
     `/etc/nilix/system.toml` restored to `glibc-base`).
  8. Runs `nilixctl profile gc --keep 2` and verifies active profile protection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT / "scripts" / "distro", ROOT / "scripts" / "iso"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_glibc_image  # noqa: E402
import build_release_images  # noqa: E402
import registry as distro_registry  # noqa: E402


def _default_nilixctl() -> Path:
    for cand in (
        ROOT / "userspace/system/target/x86_64-unknown-linux-gnu/release/nilixctl",
        ROOT / "userspace/system/target/x86_64-unknown-linux-gnu/debug/nilixctl",
    ):
        if cand.is_file():
            return cand
    return ROOT / "userspace/system/target/x86_64-unknown-linux-gnu/release/nilixctl"


def _run_nilixctl(
    nilixctl: Path,
    args: list[str],
    *,
    expect_ok: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(nilixctl), *args],
        text=True,
        capture_output=True,
        env=env,
    )
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(
            f"nilixctl {' '.join(args)} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not expect_ok and proc.returncode == 0:
        raise RuntimeError(
            f"nilixctl {' '.join(args)} unexpectedly succeeded:\nSTDOUT:\n{proc.stdout}"
        )
    return proc


def run_gate(nilixctl: Path, distro_dir: Path = ROOT / "distro") -> dict[str, object]:
    if not nilixctl.is_file():
        raise FileNotFoundError(
            f"missing nilixctl binary at {nilixctl} "
            "(build with `cargo build --release --manifest-path userspace/system/Cargo.toml -p nilixctl --target x86_64-unknown-linux-gnu`)"
        )

    reg = distro_registry.DistroRegistry(distro_dir)
    base_prof = reg.resolve_preset("glibc-base")
    root_uuid = uuid.UUID("22222222-3333-4444-5555-666666666666")
    kernel_sha = "a" * 64

    with tempfile.TemporaryDirectory(prefix="nilix-p3-blocks-gate-") as td:
        td_p = Path(td)
        rootfs = td_p / "rootfs"
        esp_dir = rootfs / "boot/efi"
        (esp_dir / "EFI/BOOT").mkdir(parents=True)
        (esp_dir / "loader").mkdir(parents=True)

        # Stage registry, rolling kernel index, initial Schema v2 nilix.cfg, and p0001.
        distro_registry.stage_registry_tree(rootfs, distro_dir)
        build_release_images.seed_rolling_kernel_rootfs(
            rootfs,
            version="1.6.0-p3gate",
            root_uuid=root_uuid,
            kernel_sha256=kernel_sha,
            base_cmdline="console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init",
            build_epoch=1765843200,
            esp_mb=256,
        )
        (esp_dir / "loader/nilix.cfg").write_text(
            build_glibc_image.build_glibc_nilix_cfg(
                "base", "1.6.0-p3gate", root_uuid, kernel_sha256=kernel_sha
            ),
            encoding="utf-8",
        )
        distro_registry.seed_declarative_profile(
            rootfs,
            base_prof,
            build_epoch=1765843200,
            kernel_version="1.6.0-p3gate",
            kernel_sha256=kernel_sha,
            keep_generations=5,
        )

        reg_installed = rootfs / "usr/share/nilix/registry"
        common = [
            "--registry",
            str(reg_installed),
            "--root",
            str(rootfs),
            "--esp",
            str(esp_dir),
            "--no-pkg",
        ]

        # 1. Inspect blocks via `block list` and `block info`.
        lst = _run_nilixctl(nilixctl, ["block", "list", *common])
        assert "display.wayland" in lst.stdout, lst.stdout
        assert "core.base" in lst.stdout, lst.stdout
        info = _run_nilixctl(nilixctl, ["block", "info", "display.wayland", *common])
        assert "nilix.gui=1" in info.stdout, info.stdout

        # 2. Dry-run add must not mutate system.toml, overlays, or profiles.
        orig_toml = (rootfs / "etc/nilix/system.toml").read_text(encoding="utf-8")
        _run_nilixctl(
            nilixctl, ["block", "add", "display.wayland", "--dry-run", *common]
        )
        assert (rootfs / "etc/nilix/system.toml").read_text(encoding="utf-8") == orig_toml
        assert os.readlink(rootfs / "var/lib/nilix/profiles/current") == "p0001"
        assert not (rootfs / "etc/xdg/weston/weston.ini").exists()

        # 3. Real `block add display.wayland` -> p0002, minimal weston.ini, start-weston-nilix,
        #    foot.ini, nilix.gui=1 on ESP, and `--no-pkg` preserves prior package inventory.
        _run_nilixctl(nilixctl, ["block", "add", "display.wayland", *common])
        assert os.readlink(rootfs / "var/lib/nilix/profiles/current") == "p0002"
        weston_path = rootfs / "etc/xdg/weston/weston.ini"
        weston_min_text = weston_path.read_text(encoding="utf-8")
        assert "/usr/bin/foot" in weston_min_text
        assert "/usr/bin/firefox-nilix" not in weston_min_text
        expected_min_sha = hashlib.sha256(
            (distro_dir / "overlays/display.wayland/etc/xdg/weston/weston-minimal.ini").read_bytes()
        ).hexdigest()
        assert hashlib.sha256(weston_path.read_bytes()).hexdigest() == expected_min_sha
        launcher_path = rootfs / "usr/bin/start-weston-nilix"
        assert launcher_path.is_file(), "display.wayland must deploy /usr/bin/start-weston-nilix"
        assert (launcher_path.stat().st_mode & 0o777) == 0o755
        assert (rootfs / "etc/xdg/foot/foot.ini").is_file()
        p2_lock = json.loads(
            (rootfs / "var/lib/nilix/profiles/p0002/system.lock.json").read_text(encoding="utf-8")
        )
        assert p2_lock["userspace"].get("pending_packages_sync") is True, p2_lock
        p2_pkg_names = {p["name"] for p in p2_lock["userspace"]["packages"]}
        assert "weston" not in p2_pkg_names, "--no-pkg must not claim weston is installed"
        cfg_wl = (esp_dir / "loader/nilix.cfg").read_text(encoding="utf-8")
        assert "nilix.gui=1" in cfg_wl, cfg_wl
        idx_wl = json.loads(
            (rootfs / "var/lib/nilix/generations/index.json").read_text(encoding="utf-8")
        )
        assert "nilix.gui=1" in idx_wl["base_cmdline"]

        # 3b. Subsequent ordinary `apply` (without `--no-pkg`) reconciles deferred packages
        #     via `apt-get` (including initial `apt-get update`) and clears `pending_packages_sync`.
        mock_bin = td_p / "mock-bin"
        mock_bin.mkdir(parents=True, exist_ok=True)
        apt_log = td_p / "apt-get.log"
        mark_log = td_p / "apt-mark.log"
        mock_apt = mock_bin / "apt-get"
        mock_apt.write_text(
            f"#!/bin/sh\necho \"$*\" >> {apt_log}\nexit 0\n",
            encoding="utf-8",
        )
        os.chmod(mock_apt, 0o755)
        mock_mark = mock_bin / "apt-mark"
        mock_mark.write_text(
            f"#!/bin/sh\necho \"$*\" >> {mark_log}\nexit 0\n",
            encoding="utf-8",
        )
        os.chmod(mock_mark, 0o755)
        mock_env = dict(os.environ)
        mock_env["PATH"] = f"{mock_bin}:{mock_env.get('PATH', '')}"
        common_live_pkg = [
            "--registry",
            str(reg_installed),
            "--root",
            str(rootfs),
            "--esp",
            str(esp_dir),
        ]
        _run_nilixctl(nilixctl, ["apply", *common_live_pkg], env=mock_env)
        assert os.readlink(rootfs / "var/lib/nilix/profiles/current") == "p0003"
        apt_calls = apt_log.read_text(encoding="utf-8")
        assert "update" in apt_calls, apt_calls
        assert "install -y --no-install-recommends --" in apt_calls, apt_calls
        assert "weston" in apt_calls, apt_calls
        assert (
            rootfs / "etc/nilix/display-launcher"
        ).read_text(encoding="utf-8") == "/usr/bin/start-weston-nilix\n"
        p3_lock = json.loads(
            (rootfs / "var/lib/nilix/profiles/p0003/system.lock.json").read_text(encoding="utf-8")
        )
        assert not p3_lock["userspace"].get("pending_packages_sync", False)
        assert "weston" in {p["name"] for p in p3_lock["userspace"]["packages"]}

        # 4. `block add desktop.apps` -> p0004, upgrades unmodified weston.ini & installs 0755 wrapper.
        _run_nilixctl(nilixctl, ["block", "add", "desktop.apps", *common])
        assert os.readlink(rootfs / "var/lib/nilix/profiles/current") == "p0004"
        assert "/usr/bin/firefox-nilix" in weston_path.read_text(encoding="utf-8")
        ff_wrapper = rootfs / "usr/bin/firefox-nilix"
        assert ff_wrapper.is_file()
        assert (ff_wrapper.stat().st_mode & 0o777) == 0o755

        # 5. User modifies weston.ini -> `profile status` reports drift, `block rm desktop.apps`
        #    preserves user-modified weston.ini (`if-unmodified`) while removing `firefox-nilix`.
        custom_weston = "[core]\n# user-customized-weston\n"
        weston_path.write_text(custom_weston, encoding="utf-8")
        st = _run_nilixctl(nilixctl, ["profile", "status", *common])
        assert "drift [modified] /etc/xdg/weston/weston.ini" in st.stdout, st.stdout

        _run_nilixctl(nilixctl, ["block", "rm", "desktop.apps", *common])
        assert os.readlink(rootfs / "var/lib/nilix/profiles/current") == "p0005"
        assert weston_path.read_text(encoding="utf-8") == custom_weston
        assert not ff_wrapper.exists()

        # 6. Conflicting blocks (`desktop.gnome` + `desktop.kde`) rejected without mutating config.
        before_conflict_toml = (rootfs / "etc/nilix/system.toml").read_text(encoding="utf-8")
        bad = _run_nilixctl(
            nilixctl,
            ["block", "add", "desktop.gnome", "desktop.kde", *common],
            expect_ok=False,
        )
        assert "conflicting blocks" in bad.stderr, bad.stderr
        assert (
            rootfs / "etc/nilix/system.toml"
        ).read_text(encoding="utf-8") == before_conflict_toml

        # 7. `profile diff p0001 p0002` + live `profile rollback p0001` uses `apt-mark manual/auto`
        #    + `apt-get autoremove -y` (protecting remaining block deps), restores pure CLI boot
        #    config, clears `/etc/nilix/display-launcher`, and removes `/usr/bin/start-weston-nilix`.
        diff = _run_nilixctl(nilixctl, ["profile", "diff", "p0001", "p0002", *common])
        assert "+ block display.wayland" in diff.stdout, diff.stdout

        _run_nilixctl(
            nilixctl, ["profile", "rollback", "p0001", *common_live_pkg], env=mock_env
        )
        active_after_rb = os.readlink(rootfs / "var/lib/nilix/profiles/current")
        assert active_after_rb == "p0006", active_after_rb
        mark_calls = mark_log.read_text(encoding="utf-8")
        assert "manual --" in mark_calls, mark_calls
        assert "auto --" in mark_calls and "weston" in mark_calls, mark_calls
        apt_calls_after_rb = apt_log.read_text(encoding="utf-8")
        assert " autoremove -y" in apt_calls_after_rb, apt_calls_after_rb
        assert " remove -y" not in apt_calls_after_rb, apt_calls_after_rb
        assert not launcher_path.exists(), "rollback to CLI base must remove start-weston-nilix"
        assert (rootfs / "etc/nilix/display-launcher").read_text(encoding="utf-8") == ""
        cfg_rb = (esp_dir / "loader/nilix.cfg").read_text(encoding="utf-8")
        assert "nilix.gui=1" not in cfg_rb, cfg_rb
        idx_rb = json.loads(
            (rootfs / "var/lib/nilix/generations/index.json").read_text(encoding="utf-8")
        )
        assert "nilix.gui=1" not in idx_rb["base_cmdline"]
        toml_rb = (rootfs / "etc/nilix/system.toml").read_text(encoding="utf-8")
        assert "display.wayland" not in toml_rb

        # 8. `profile gc --keep 2` retains only the newest 2 profiles including active `p0006`.
        _run_nilixctl(nilixctl, ["profile", "gc", "--keep", "2", *common])
        remaining = sorted(
            p.name
            for p in (rootfs / "var/lib/nilix/profiles").iterdir()
            if p.is_dir() and p.name.startswith("p")
        )
        assert remaining == ["p0005", "p0006"], remaining
        assert os.readlink(rootfs / "var/lib/nilix/profiles/current") == "p0006"

    return {
        "status": "PASS",
        "nilixctl": str(nilixctl),
        "checks": [
            "block-list-info",
            "apply-dry-run",
            "block-add-display.wayland-and-esp-cmdline",
            "block-add-desktop.apps-and-overlay-upgrade",
            "profile-status-drift-and-if-unmodified-preserve",
            "conflict-rejection-gnome-kde",
            "profile-diff-and-rollback-cli-restore",
            "profile-gc-retention",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nilixctl", type=Path, default=_default_nilixctl())
    ap.add_argument("--distro-dir", type=Path, default=ROOT / "distro")
    args = ap.parse_args(argv)
    summary = run_gate(args.nilixctl, args.distro_dir)
    print(json.dumps(summary, indent=2))
    print("DECLARATIVE-BLOCKS-GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
