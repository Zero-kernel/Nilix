"""Offline signature, pin, and cache checks for the ISO builders."""

import base64
import gzip
import hashlib
import io
import lzma
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/iso"))
import build_desktop_image as apk  # noqa: E402
import build_glibc_image as deb  # noqa: E402
import package_indexes  # noqa: E402
import registry  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture_substrate_key(base, substrate, name, data, signer=None):
    keys = base / "keys/upstream"
    keys.mkdir(parents=True, exist_ok=True)
    (keys / name).write_bytes(data)
    return replace(
        substrate,
        source_path=base / "substrates" / substrate.source_path.name,
        index_key=name,
        index_key_sha256=sha(data),
        index_signer=signer,
    )


class SubstrateKeys(unittest.TestCase):
    def test_real_pins_are_present_in_staged_registry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            registry.stage_registry_tree(root)
            staged = registry.DistroRegistry(root / "usr/share/nilix/registry")
            for sub in (deb._GLIBC_SUBSTRATE, apk._MUSL_SUBSTRATE):
                self.assertTrue(sub.read_index_key())
                self.assertEqual(sub.read_index_key(), staged.substrates[sub.id].read_index_key())
                with self.assertRaisesRegex(RuntimeError, "key SHA-256 mismatch"):
                    replace(sub, index_key_sha256="0" * 64).read_index_key()
                with self.assertRaisesRegex(RuntimeError, "no pinned"):
                    replace(sub, index_key=None).read_index_key()
                with self.assertRaisesRegex(RuntimeError, "cannot read pinned index key"):
                    replace(staged.substrates[sub.id], index_key="missing.pub").read_index_key()

    def test_reject_invalid_key_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            distro = Path(td) / "distro"
            shutil.copytree(ROOT / "distro", distro)
            sub = deb._GLIBC_SUBSTRATE
            path = distro / "substrates" / sub.source_path.name
            text = path.read_text()
            for original, bad in (
                (sub.index_key, "../key.gpg"),
                (sub.index_key_sha256, "abc"),
                (sub.index_signer, "123"),
            ):
                with self.subTest(original=original):
                    path.write_text(text.replace(original, bad))
                    with self.assertRaisesRegex(ValueError, "upstream.index_"):
                        registry.DistroRegistry(distro)


class DebianIndexTests(unittest.TestCase):
    data = lzma.compress(b"Package: hello\nVersion: 1\nFilename: hello.deb\nSHA256: " + b"0" * 64)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cache = self.base / "cache"
        self.cache.mkdir()
        self.index = self.cache / "Packages-trixie-amd64.xz"
        self.signed = self.cache / "InRelease-trixie"
        self.remote = self.base / "mirror"
        self.remote_index = self.remote / "dists/trixie/main/binary-amd64/Packages.xz"
        self.remote_index.parent.mkdir(parents=True)
        self.remote_index.write_bytes(self.data)

    def load(self, pin=None):
        return deb.load_debian_index(self.remote.as_uri(), "trixie", "amd64", self.cache, pin)

    def test_pin_is_mandatory_on_download_and_cache_hit(self):
        pinned = replace(deb._GLIBC_SUBSTRATE, index_sha256=sha(self.data))
        with mock.patch.object(deb, "_GLIBC_SUBSTRATE", pinned):
            self.assertIn("hello", self.load()[0])
            self.assertFalse(self.signed.exists())
            self.assertIn("hello", self.load(sha(self.data).upper())[0])
            with self.assertRaisesRegex(ValueError, "conflicts"):
                self.load("a" * 64)
            self.index.write_bytes(self.data + b"extra")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                self.load()

    def test_download_mismatch_never_parsed(self):
        self.remote_index.write_bytes(b"modified")
        with mock.patch("time.sleep"), self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            self.load(sha(self.data))
        self.assertFalse(self.index.exists())

    def test_lock_snapshot_uses_the_authenticated_index_digest(self):
        pin = sha(self.data)
        for configured in (True, False):
            sub = replace(deb._GLIBC_SUBSTRATE, index_sha256=pin if configured else None)
            with self.subTest(configured=configured), mock.patch.object(deb, "_GLIBC_SUBSTRATE", sub):
                _, _, snapshot = deb._load_debian_index_with_snapshot(
                    self.remote.as_uri(),
                    "trixie",
                    "amd64",
                    self.cache,
                    pin,
                    package_pins=None,
                )
                self.assertEqual(snapshot, sub.verified_snapshot if configured else f"unpinned:sha256:{pin}")

    def test_unsigned_manifest_rejected_even_for_well_formed_cached_index(self):
        self.signed.write_bytes(b"Codename: trixie\nSHA256:\n")
        self.index.write_bytes(self.data)
        with self.assertRaisesRegex(RuntimeError, "missing Debian InRelease signature"):
            self.load()


@unittest.skipUnless(shutil.which("gpg") and shutil.which("gpgv"), "requires GnuPG")
class SignedDebianIndexTests(unittest.TestCase):
    data = DebianIndexTests.data

    @classmethod
    def gpg(cls, *args, data=None):
        return subprocess.run(
            [
                "gpg",
                "--no-options",
                "--homedir",
                str(cls.home),
                "--batch",
                "--pinentry-mode",
                "loopback",
                "--passphrase",
                "",
                *args,
            ],
            input=data,
            capture_output=True,
            check=True,
        ).stdout

    @classmethod
    def setUpClass(cls):
        home = tempfile.TemporaryDirectory(prefix="")
        cls.addClassCleanup(home.cleanup)
        cls.home = Path(home.name)
        cls.addClassCleanup(
            subprocess.run,
            ["gpgconf", "--homedir", str(cls.home), "--kill", "gpg-agent"],
            check=True,
        )
        cls.gpg("--quick-generate-key", "Nilix test archive <test@example.invalid>", "ed25519", "sign", "0")
        listing = cls.gpg("--with-colons", "--list-keys").decode().splitlines()
        fingerprint = next(row.split(":")[9] for row in listing if row.startswith("fpr:"))
        cls.sub = fixture_substrate_key(
            cls.home, deb._GLIBC_SUBSTRATE, "test.gpg", cls.gpg("--export"), fingerprint
        )
        cls.line = f" {sha(cls.data)} {len(cls.data)} main/binary-amd64/Packages.xz\n"
        cls.release = cls.sign("Codename: trixie\nSHA256:\n" + cls.line)

    @classmethod
    def sign(cls, text):
        return cls.gpg("--armor", "--clearsign", data=text.encode())

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.cache = base / "cache"
        self.mirror = base / "mirror"
        remote = self.mirror / "dists/trixie"
        index = remote / "main/binary-amd64/Packages.xz"
        index.parent.mkdir(parents=True)
        index.write_bytes(self.data)
        (remote / "InRelease").write_bytes(self.release)
        patch = mock.patch.object(deb, "_GLIBC_SUBSTRATE", self.sub)
        patch.start()
        self.addCleanup(patch.stop)

    def load(self):
        return deb.load_debian_index(self.mirror.as_uri(), "trixie", "amd64", self.cache)

    def test_signed_download_cache_recheck_and_tampering(self):
        self.assertIn("hello", self.load()[0])
        with mock.patch.object(deb, "_download_atomic", side_effect=AssertionError("unexpected download")):
            self.assertIn("hello", self.load()[0])
            index = self.cache / "Packages-trixie-amd64.xz"
            index.write_bytes(self.data + b"\0")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                self.load()
            index.write_bytes(self.data)
            (self.cache / "InRelease-trixie").write_bytes(self.release.replace(b"trixie", b"broken"))
            with self.assertRaisesRegex(RuntimeError, "signature verification failed"):
                self.load()
            (self.cache / "InRelease-trixie").write_bytes(self.release + b"extra")
            with self.assertRaisesRegex(RuntimeError, "signature envelope"):
                self.load()

    def test_wrong_signer_and_missing_verifier_fail_closed(self):
        with (
            mock.patch.object(deb, "_GLIBC_SUBSTRATE", replace(self.sub, index_signer="0" * 40)),
            self.assertRaisesRegex(RuntimeError, "signature verification failed"),
        ):
            self.load()
        with (
            mock.patch.object(package_indexes.subprocess, "run", side_effect=FileNotFoundError),
            self.assertRaisesRegex(RuntimeError, "gpgv is required"),
        ):
            self.load()

    def test_signed_manifest_must_identify_suite_path_digest_and_size(self):
        self.cache.mkdir()
        (self.cache / "Packages-trixie-amd64.xz").write_bytes(self.data)
        prefix = "Codename: trixie\nSHA256:\n"
        for text, error in (
            (prefix.replace("trixie", "bookworm") + self.line, "codename"),
            (prefix + self.line.replace("amd64", "arm64"), "one SHA256 entry"),
            (prefix + self.line * 2, "one SHA256 entry"),
            (prefix.replace("SHA256:", "SHA512:") + self.line, "one SHA256 section"),
            (prefix + self.line.replace(sha(self.data), "x" * 64), "invalid SHA256"),
            (prefix + self.line.replace(f" {len(self.data)} ", " 1 "), "size mismatch"),
        ):
            with self.subTest(error=error):
                (self.cache / "InRelease-trixie").write_bytes(self.sign(text))
                with self.assertRaisesRegex(RuntimeError, error):
                    self.load()


def tar_stream(entries, *, header=False):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        for name, content in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tf.addfile(member, io.BytesIO(content))
        end = tf.offset if header else None
    return gzip.compress(buf.getvalue()[:end], mtime=0)


class AlpineIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Cryptodome.PublicKey import RSA

        cls.key = RSA.generate(2048)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cache = self.base / "cache"
        self.cache.mkdir()
        self.verified = self.base / "verified"
        self.sub = fixture_substrate_key(
            self.base,
            apk._MUSL_SUBSTRATE,
            "release.rsa.pub",
            self.key.public_key().export_key(),
        )
        self.sub = replace(self.sub, mirror=(self.base / "mirror").as_uri())
        self.main = self.cache / "APKINDEX-main.tar.gz"
        self.community = self.cache / "APKINDEX-community.tar.gz"
        self.main_data = tar_stream({"APKINDEX": b"P:app\nV:1\nD:lib\n\n"})
        self.community_data = tar_stream({"APKINDEX": b"P:lib\nV:2\n\n"})
        self.profile = replace(apk._MUSL_PRESETS["base"], substrate=self.sub, packages=("app",))

    def signed(self, data, name="release.rsa.pub", *, extra=None):
        from Cryptodome.Hash import SHA1
        from Cryptodome.Signature import pkcs1_15

        signature = pkcs1_15.new(self.key).sign(SHA1.new(data))
        entries = {f".SIGN.RSA.{name}": signature}
        if extra:
            entries.update(extra)
        return tar_stream(entries, header=True) + data

    def test_signed_download_and_offline_database_recheck(self):
        for repo, data in (("main", self.main_data), ("community", self.community_data)):
            path = self.base / f"mirror/v3.22/{repo}/x86_64/APKINDEX.tar.gz"
            path.parent.mkdir(parents=True)
            path.write_bytes(self.signed(data))
        with mock.patch.object(apk.fetch_alpine_sysroot, "DEFAULT_CACHE_DIR", self.cache):
            packages, snapshot = apk._prepare_apk_packages(self.profile, self.verified, download=False)
            self.assertEqual([p["P"] for p in packages], ["app", "lib"])
            self.assertEqual(snapshot, apk._compute_apk_index_snapshot(self.cache))
            self.assertEqual((self.verified / self.main.name).read_bytes(), self.main_data)
            self.assertEqual((self.verified / self.community.name).read_bytes(), self.community_data)
            shutil.rmtree(self.base / "mirror")
            db = self.base / "root"
            apk.initialize_apk_database(db, "base", 1, profile=self.profile)
            self.assertIn("P:lib", (db / "lib/apk/db/installed").read_text())
            for index in (self.main, self.community):
                data = index.read_bytes()
                index.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with (
                    self.subTest(repo=index.name),
                    mock.patch.object(apk.fetch_alpine_sysroot, "load_apk_indexes") as parse,
                ):
                    with self.assertRaisesRegex(RuntimeError, "APKINDEX signature"):
                        apk.initialize_apk_database(db, "base", 1, profile=self.profile)
                    parse.assert_not_called()
                index.write_bytes(data)

    def test_missing_untrusted_or_invalid_signatures_fail_closed(self):
        self.community.write_bytes(self.signed(self.community_data))
        for raw in (
            self.main_data,
            b"bad gzip",
            self.signed(self.main_data, name="../untrusted.rsa.pub"),
            self.signed(self.main_data, extra={"APKINDEX": b"P:other\n"}),
            self.signed(self.main_data) + self.community_data,
            self.signed(self.main_data)[: -len(self.main_data)] + self.community_data,
            tar_stream({".SIGN.RSA.release.rsa.pub": b"\0" * 256}) + self.main_data,
        ):
            with self.subTest(length=len(raw)):
                self.main.write_bytes(raw)
                with self.assertRaisesRegex(RuntimeError, "APKINDEX signature"):
                    apk._prepare_apk_indexes(self.sub, self.cache, self.verified)

    def test_explicit_pin_covers_all_components_and_fails_on_mismatch(self):
        self.main.write_bytes(self.main_data)
        self.community.write_bytes(self.community_data)
        expected = sha(b"main\0" + self.main_data + b"community\0" + self.community_data)
        pinned = replace(self.sub, index_sha256=expected, index_key=None)
        snapshot = apk._prepare_apk_indexes(pinned, self.cache, self.verified)
        self.assertEqual(snapshot, self.sub.verified_snapshot)
        self.community.write_bytes(self.main_data)
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            apk._prepare_apk_indexes(pinned, self.cache, self.verified)
        with self.assertRaisesRegex(ValueError, "main and community"):
            apk._prepare_apk_indexes(replace(pinned, components=("main",)), self.cache, self.verified)

    def test_cached_package_must_match_index_control_and_data_hashes(self):
        data = tar_stream({"usr/bin/app": b"program"})
        info = f"pkgname = app\ndatahash = {sha(data)}\n".encode()
        control = tar_stream({".PKGINFO": info}, header=True)
        envelope = tar_stream({"untrusted": b"ignored"}, header=True)
        raw = envelope + control + data
        checksum = "Q1" + base64.b64encode(hashlib.sha1(control).digest()).decode()
        meta = {"P": "app", "S": str(len(raw)), "C": checksum}
        self.assertEqual(package_indexes.verified_apk_payload(raw, meta), control + data)
        with self.assertRaisesRegex(RuntimeError, "control checksum"):
            package_indexes.verified_apk_payload(raw, {**meta, "C": "wrong"})

        index = f"P:app\nV:1\nS:{len(raw)}\nC:{checksum}\n\n".encode()
        self.main.write_bytes(self.signed(tar_stream({"APKINDEX": index})))
        self.community.write_bytes(self.signed(self.community_data))
        (self.cache / "main").mkdir()
        package = self.cache / "main/app-1.apk"
        package.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with (
            mock.patch.object(apk.fetch_alpine_sysroot, "DEFAULT_CACHE_DIR", self.cache),
            self.assertRaisesRegex(RuntimeError, "payload SHA-256 mismatch"),
        ):
            apk._prepare_apk_packages(self.profile, self.verified, download=True)
        self.assertFalse((self.verified / "main/app-1.apk").exists())


if __name__ == "__main__":
    unittest.main()
