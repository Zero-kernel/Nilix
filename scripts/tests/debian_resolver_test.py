"""Debian package selection, dependency closure, and seeded dpkg metadata."""

import hashlib
import lzma
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "iso"))
import build_glibc_image as deb


def package(name, version="1", depends="", provides=""):
    return {
        "Package": name,
        "Version": version,
        "Architecture": "amd64",
        "Filename": f"pool/{name}_{version}.deb",
        "SHA256": "a" * 64,
        "Depends": depends,
        "Provides": provides,
    }


class DebianVersions(unittest.TestCase):
    def test_order(self):
        pairs = [
            ("1:99.9-999", "2:0.1"),
            ("9:1", "10:1"),
            ("1~~", "1~~a"),
            ("1~~a", "1~"),
            ("1~", "1"),
            ("1.0~rc2-1", "1.0~rc10-1"),
            ("1.0~rc10-1", "1.0"),
            ("1.0", "1.0a"),
            ("1.0Z", "1.0a"),
            ("1.0z", "1.0+git"),
            ("2.1+git", "2.1.1"),
            ("1.0002", "1.10"),
            ("1.0-1~deb13u1", "1.0-1"),
            ("1.0-2", "1.0-10"),
            ("1.0-1+b9", "1.0-1+b10"),
            ("1-2-10", "1-10-1"),
            ("1.0-9", "1.0.1-1"),
            ("1-" + "9" * 5000, "1-1" + "0" * 5000),
        ]
        for older, newer in pairs:
            with self.subTest(older=older, newer=newer):
                self.assertEqual(deb.compare_debian_versions(older, newer), -1)
                self.assertEqual(deb.compare_debian_versions(newer, older), 1)

    def test_equivalent_versions(self):
        for left, right in (
            ("0:1.0", "1.0-0"),
            ("1.0-00", "1.0"),
            ("1:01.02-003", "01:1.2-3"),
            ("1a", "1a0"),
            ("1.0~rc2-3+b1", "1.0~rc2-3+b1"),
        ):
            with self.subTest(left=left, right=right):
                self.assertEqual(deb.compare_debian_versions(left, right), 0)

    def test_multi_stanza_index_selects_latest_or_exact_pin_and_its_provides(self):
        variants = [
            package("tool", "1.0-2", provides="old-api"),
            package("tool", "1.0-10", provides="current-api (= 3)"),
            package("tool", "1.0-02", provides="other-api"),
        ]
        for stanzas in (variants, list(reversed(variants))):
            text = "\n\n".join("\n".join(f"{k}: {v}" for k, v in stanza.items()) for stanza in stanzas)
            data = lzma.compress(text.encode())
            digest = hashlib.sha256(data).hexdigest()
            with tempfile.TemporaryDirectory() as td:
                cache = Path(td)
                (cache / "Packages-trixie-amd64.xz").write_bytes(data)
                args = ("unused", "trixie", "amd64", cache, digest)
                pkgs, providers = deb.load_debian_index(*args)
                self.assertEqual(pkgs["tool"]["Version"], "1.0-10")
                self.assertEqual(providers, {"current-api": ["tool"]})
                pinned, providers = deb.load_debian_index(*args, package_pins={"tool": "1.0-02"})
                self.assertEqual(pinned["tool"]["Filename"], "pool/tool_1.0-02.deb")
                self.assertEqual(providers, {"other-api": ["tool"]})
                with self.assertRaisesRegex(RuntimeError, "tool=2.0"):
                    deb.load_debian_index(*args, package_pins={"tool": "2.0"})


class DebianDependencies(unittest.TestCase):
    def resolve(self, clause, *dependencies, field="Depends", roots=("app",), skip=()):
        packages, providers = {}, {}
        app = package("app")
        app[field] = clause
        for stanza in (app, *dependencies):
            deb._record_stanza(stanza, packages, providers)
        resolved = deb.resolve_packages(list(roots), packages, providers, skip_packages=frozenset(skip))
        return [meta["Package"] for meta in resolved]

    def test_all_relations_are_enforced_including_on_selected_packages(self):
        for op, versions in {
            "=": ("1.0-0",),
            ">=": ("1.0-0", "1.0-1"),
            "<=": ("1~rc1", "1.0-0"),
            ">>": ("1.0-1",),
            "<<": ("1~rc1",),
        }.items():
            for version in ("1~rc1", "1.0-0", "1.0-1"):
                clause = f"lib:any ({op} 1.0)"
                args = (clause, package("lib", version))
                with self.subTest(op=op, version=version):
                    if version in versions:
                        self.assertEqual(self.resolve(*args), ["app", "lib"])
                    else:
                        with self.assertRaisesRegex(RuntimeError, "app Depends.*lib:any"):
                            self.resolve(*args, roots=("lib", "app"))

    def test_alternatives_cycles_and_versioned_virtual_dependencies(self):
        self.assertEqual(
            self.resolve(
                "old (>= 2) | new:amd64 (= 1:1), new",
                package("old"),
                package("new", "1:1", "app"),
            ),
            ["app", "new"],
        )
        self.assertEqual(
            self.resolve(
                "api (>= 2.1)",
                package("first", "99", provides="api"),
                package("second", "99", provides="api (= 2)"),
                package("third", "1", provides="api (= 2.1-1)"),
            ),
            ["app", "third"],
        )
        with self.assertRaisesRegex(RuntimeError, "unsatisfied.*api"):
            self.resolve("api (>> 4)", package("lib", "9", provides="api"), roots=("lib", "app"))
        self.assertEqual(self.resolve("api", package("lib", provides="api")), ["app", "lib"])

    def test_missing_or_invalid_required_clauses_fail_closed(self):
        for field in ("Pre-Depends", "Depends"):
            for clause in ("missing", "excluded | missing", "excluded | lib (>> 1)", "lib (!= 2)"):
                with (
                    self.subTest(field=field, clause=clause),
                    self.assertRaisesRegex(RuntimeError, f"app {field}"),
                ):
                    self.resolve(clause, package("lib"), field=field, skip=("excluded",))
        self.assertEqual(
            self.resolve(
                "skip-a (>= 2) | skip-b, lib",
                package("lib"),
                skip=("skip-a", "skip-b"),
            ),
            ["app", "lib"],
        )
        with self.assertRaisesRegex(RuntimeError, "missing-root"):
            self.resolve("", roots=("missing-root",))

    def test_explicit_package_is_not_displaced_by_another_root_providing_it(self):
        self.assertEqual(
            self.resolve("", package("compat", provides="app"), roots=("compat", "app")),
            ["app", "compat"],
        )

    def test_filter_strips_only_explicit_exclusions(self):
        self.assertEqual(
            deb._filter_dep_field(
                "missing (>> 9), excluded:any | api (= 1), omitted, installed | missing-alt",
                frozenset({"excluded", "omitted"}),
                available_providers=frozenset({"installed"}),
            ),
            "missing (>> 9), api (= 1), installed | missing-alt",
        )


if __name__ == "__main__":
    unittest.main()
