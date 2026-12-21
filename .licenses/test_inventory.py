# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from importlib.metadata import PathDistribution
from pathlib import Path
from unittest.mock import patch

INVENTORY_PATH = Path(__file__).with_name("inventory.py")
_SPEC = importlib.util.spec_from_file_location("_license_inventory", INVENTORY_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load license inventory helper from {INVENTORY_PATH}")
inventory = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(inventory)


class TestCompleteLicenseFiles(unittest.TestCase):
    """Exercise license-file collection from installed distribution metadata."""

    def make_distribution(
        self, root: Path, *, missing_declared_path: bool = False
    ) -> PathDistribution:
        """Create a metadata distribution with declared and fallback licenses."""
        site_packages = root / "site-packages"
        dist_info = site_packages / "demo_package-1.0.dist-info"
        terms_license_file = (
            "License-File: missing/terms.txt\n"
            if missing_declared_path
            else "License-File: docs/terms.txt\n"
        )
        files = {
            "demo_package-1.0.dist-info/METADATA": (
                "Metadata-Version: 2.1\n"
                "Name: demo-package\n"
                "Version: 1.0\n"
                "License-File: LICENSE.APACHE\n"
                "License-File: docs/LICENSE.BSD.txt\n"
                f"{terms_license_file}"
                "\n"
            ),
            "demo_package-1.0.dist-info/licenses/LICENSE.APACHE": (
                "Apache terms  \n\n"
            ),
            "demo_package-1.0.dist-info/docs/LICENSE.BSD.txt": "BSD terms\n",
            "demo_package-1.0.dist-info/docs/terms.txt": "Declared-only terms\n",
            "demo_package/vendor/Gaia-LICENSE.txt": "Gaia terms\n",
            "demo_package/vendor/License-ThirdParty.TXT": "Third-party terms\n",
            "demo_package/legal/Notice-extra.txt": "Notice terms\n",
            "demo_package/deep/COPYING.data": "Copying terms\n",
            "demo_package/Copyright-2026.md": "Copyright terms\n",
            "demo_package/README.md": "Not a license file\n",
        }
        rows = []
        for relative_path, content in files.items():
            target = site_packages / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            rows.append((relative_path, "", ""))

        with (dist_info / "RECORD").open("w", encoding="utf-8", newline="") as record:
            csv.writer(record).writerows(rows)
        return PathDistribution(dist_info)

    def test_collects_declared_and_nested_mixed_case_license_files(self) -> None:
        """Include declared paths and all nested license-like installed files."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dist = self.make_distribution(root)
            original_row = {
                "Name": "demo-package",
                "Version": "1.0",
                "License": "Apache-2.0 AND BSD-3-Clause",
                "URL": "https://example.invalid/demo-package",
                "LicenseFile": "previous/path.txt",
                "LicenseText": "previous text",
            }

            result = inventory.complete_license_files(original_row, dist)

            expected_paths = {
                "demo_package-1.0.dist-info/licenses/LICENSE.APACHE",
                "demo_package-1.0.dist-info/docs/LICENSE.BSD.txt",
                "demo_package-1.0.dist-info/docs/terms.txt",
                "demo_package/vendor/Gaia-LICENSE.txt",
                "demo_package/vendor/License-ThirdParty.TXT",
                "demo_package/legal/Notice-extra.txt",
                "demo_package/deep/COPYING.data",
                "demo_package/Copyright-2026.md",
            }
            self.assertIsNot(result, original_row)
            self.assertEqual(original_row["LicenseFile"], "previous/path.txt")
            self.assertEqual(set(result["LicenseFile"].splitlines()), expected_paths)
            self.assertTrue(
                all(not Path(path).is_absolute() for path in expected_paths)
            )
            self.assertNotIn("README.md", result["LicenseFile"])

            for relative_path, text in (
                ("demo_package-1.0.dist-info/licenses/LICENSE.APACHE", "Apache terms"),
                ("demo_package-1.0.dist-info/docs/LICENSE.BSD.txt", "BSD terms"),
                ("demo_package-1.0.dist-info/docs/terms.txt", "Declared-only terms"),
                ("demo_package/vendor/Gaia-LICENSE.txt", "Gaia terms"),
                ("demo_package/vendor/License-ThirdParty.TXT", "Third-party terms"),
                ("demo_package/legal/Notice-extra.txt", "Notice terms"),
                ("demo_package/deep/COPYING.data", "Copying terms"),
                ("demo_package/Copyright-2026.md", "Copyright terms"),
            ):
                self.assertIn(
                    f"===== {relative_path} =====\n{text}", result["LicenseText"]
                )
            self.assertNotIn("Apache terms  ", result["LicenseText"])
            self.assertEqual(result["LicenseText"], result["LicenseText"].rstrip())

    def test_missing_declared_license_file_is_rejected(self) -> None:
        """Reject metadata that declares a file absent from the installed RECORD."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            dist = self.make_distribution(
                Path(temporary_directory), missing_declared_path=True
            )
            row = {
                "Name": "demo-package",
                "Version": "1.0",
                "License": "Apache-2.0",
                "URL": "https://example.invalid/demo-package",
                "LicenseFile": "UNKNOWN",
                "LicenseText": "UNKNOWN",
            }

            with self.assertRaisesRegex(ValueError, "declared license file missing"):
                inventory.complete_license_files(row, dist)


class TestCollectInventory(unittest.TestCase):
    """Exercise completeness checks for one exported installation pass."""

    def make_distribution(
        self, root: Path, name: str, version: str
    ) -> PathDistribution:
        """Create a minimal installed distribution for an exact lock entry."""
        dist_info_name = f"{name.replace('-', '_')}-{version}.dist-info"
        site_packages = root / "site-packages"
        dist_info = site_packages / dist_info_name
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\n",
            encoding="utf-8",
        )
        (dist_info / "RECORD").write_text(
            f"{dist_info_name}/METADATA,,\n", encoding="utf-8"
        )
        return PathDistribution(dist_info)

    def write_raw(self, path: Path, rows: list[dict[str, str]]) -> None:
        """Write pip-licenses-style raw records for one collection pass."""
        path.write_text(json.dumps(rows), encoding="utf-8")

    def write_lock(self, path: Path, packages: list[tuple[str, str]]) -> None:
        """Write the minimal exported lock fields used by collection."""
        path.write_text(
            "".join(
                f'[[packages]]\nname = "{name}"\nversion = "{version}"\n\n'
                for name, version in packages
            ),
            encoding="utf-8",
        )

    def raw_row(self, name: str, version: str) -> dict[str, str]:
        """Return a complete raw record for one package version."""
        return {
            "Name": name,
            "Version": version,
            "License": "MIT",
            "URL": f"https://example.invalid/{name}",
            "LicenseFile": "UNKNOWN",
            "LicenseText": "UNKNOWN",
        }

    def test_rejects_empty_or_truncated_raw_output_without_writing_snapshot(
        self,
    ) -> None:
        """Reject incomplete tool output before changing the pass snapshot."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            installed = [
                self.make_distribution(root, "first-package", "1.0"),
                self.make_distribution(root, "second-package", "2.0"),
            ]
            raw = root / "raw.json"
            output = root / "snapshot.json"
            lock = root / "pylock.toml"
            self.write_lock(lock, [("first-package", "1.0"), ("second-package", "2.0")])
            output.write_bytes(b"previous pass snapshot\n")

            with patch.object(
                inventory.importlib.metadata, "distributions", return_value=installed
            ):
                for rows in ([], [self.raw_row("first-package", "1.0")]):
                    with self.subTest(rows=rows):
                        self.write_raw(raw, rows)
                        with self.assertRaises(ValueError):
                            inventory.collect_inventory(raw, output, lock)
                        self.assertEqual(
                            output.read_bytes(), b"previous pass snapshot\n"
                        )

    def test_filters_raw_and_installed_stale_versions_from_export(self) -> None:
        """Keep only the exact exported name/version among installed records."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            desired = self.make_distribution(root, "demo-package", "1.0")
            stale_version = self.make_distribution(root, "demo-package", "0.9")
            stale_package = self.make_distribution(root, "old-package", "4.0")
            raw = root / "raw.json"
            output = root / "snapshot.json"
            lock = root / "pylock.toml"
            self.write_lock(lock, [("demo-package", "1.0")])
            self.write_raw(
                raw,
                [
                    self.raw_row("demo-package", "1.0"),
                    self.raw_row("demo-package", "0.9"),
                    self.raw_row("old-package", "4.0"),
                ],
            )

            with patch.object(
                inventory.importlib.metadata,
                "distributions",
                return_value=[desired, stale_version, stale_package],
            ):
                inventory.collect_inventory(raw, output, lock)

            captured = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                [(row["Name"], row["Version"]) for row in captured],
                [("demo-package", "1.0")],
            )


class TestMergeInventory(unittest.TestCase):
    """Exercise provenance-preserving snapshot and override merging."""

    def write_snapshot(self, path: Path, rows: list[dict[str, str]]) -> None:
        """Write one JSON inventory snapshot for a merge test."""
        path.write_text(json.dumps(rows), encoding="utf-8")

    def test_preserves_versions_and_distinct_same_version_evidence(self) -> None:
        """Retain version differences and all distinct same-version text blocks."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first_snapshot = root / "first.json"
            second_snapshot = root / "second.json"
            overrides = root / "overrides.json"
            overrides.write_text('{"overrides": {}}', encoding="utf-8")
            self.write_snapshot(
                first_snapshot,
                [
                    {
                        "Name": "e3nn",
                        "Version": "0.5.1",
                        "License": "MIT",
                        "URL": "https://example.invalid/e3nn",
                        "LicenseFile": "e3nn/LICENSE-0.5.txt",
                        "LicenseText": "===== e3nn/LICENSE-0.5.txt =====\ne3nn 0.5 terms",
                    },
                    {
                        "Name": "demo_library",
                        "Version": "1.0",
                        "License": "BSD-3-Clause",
                        "URL": "https://example.invalid/demo-library",
                        "LicenseFile": "demo/LICENSE-A.txt",
                        "LicenseText": "===== demo/LICENSE-A.txt =====\nfirst license text",
                    },
                    {
                        "Name": "textlib",
                        "Version": "1.0",
                        "License": "MIT",
                        "URL": "https://example.invalid/textlib",
                        "LicenseFile": "textlib/LICENSE-v1.txt",
                        "LicenseText": "===== textlib/LICENSE-v1.txt =====\ntextlib one",
                    },
                ],
            )
            self.write_snapshot(
                second_snapshot,
                [
                    {
                        "Name": "e3nn",
                        "Version": "0.6.0",
                        "License": "MIT",
                        "URL": "https://example.invalid/e3nn",
                        "LicenseFile": "e3nn/LICENSE-0.6.txt",
                        "LicenseText": "===== e3nn/LICENSE-0.6.txt =====\ne3nn 0.6 terms",
                    },
                    {
                        "Name": "demo-library",
                        "Version": "1.0",
                        "License": "BSD-3-Clause",
                        "URL": "https://example.invalid/demo-library",
                        "LicenseFile": "demo/LICENSE-B.txt",
                        "LicenseText": "===== demo/LICENSE-B.txt =====\nsecond license text",
                    },
                    {
                        "Name": "demo-library",
                        "Version": "1.0",
                        "License": "BSD-3-Clause",
                        "URL": "https://example.invalid/demo-library",
                        "LicenseFile": "demo/LICENSE-A.txt",
                        "LicenseText": "===== demo/LICENSE-A.txt =====\nfirst license text",
                    },
                    {
                        "Name": "textlib",
                        "Version": "2.0",
                        "License": "Apache-2.0",
                        "URL": "https://example.invalid/textlib",
                        "LicenseFile": "textlib/LICENSE-v2.txt",
                        "LicenseText": "===== textlib/LICENSE-v2.txt =====\ntextlib two",
                    },
                ],
            )

            merged = inventory.merge_inventory(
                [first_snapshot, second_snapshot], overrides
            )

            e3nn_versions = {
                row["Version"] for row in merged if row["Name"].casefold() == "e3nn"
            }
            self.assertEqual(e3nn_versions, {"0.5.1", "0.6.0"})
            textlib_versions = {
                row["Version"] for row in merged if row["Name"].casefold() == "textlib"
            }
            self.assertEqual(textlib_versions, {"1.0", "2.0"})

            demo_rows = [
                row
                for row in merged
                if row["Name"].casefold().replace("_", "-") == "demo-library"
            ]
            self.assertEqual(len(demo_rows), 1)
            demo_row = demo_rows[0]
            self.assertEqual(
                demo_row["LicenseFile"].splitlines(),
                ["demo/LICENSE-A.txt", "demo/LICENSE-B.txt"],
            )
            self.assertIn(
                "===== demo/LICENSE-A.txt =====\nfirst license text",
                demo_row["LicenseText"],
            )
            self.assertIn(
                "===== demo/LICENSE-B.txt =====\nsecond license text",
                demo_row["LicenseText"],
            )
            self.assertEqual(demo_row["LicenseText"].count("demo/LICENSE-A.txt"), 1)

    def test_override_label_preserves_known_license_text(self) -> None:
        """Apply override labels while replacing only unknown text with evidence."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            snapshot = root / "snapshot.json"
            overrides = root / "overrides.json"
            self.write_snapshot(
                snapshot,
                [
                    {
                        "Name": "demo_pkg",
                        "Version": "1.0",
                        "License": "UNKNOWN",
                        "URL": "https://example.invalid/demo",
                        "LicenseFile": "",
                        "LicenseText": "UNKNOWN",
                    },
                    {
                        "Name": "known_pkg",
                        "Version": "1.0",
                        "License": "UNKNOWN",
                        "URL": "https://example.invalid/known",
                        "LicenseFile": "known/LICENSE",
                        "LicenseText": "===== known/LICENSE =====\nactual license text",
                    },
                ],
            )
            overrides.write_text(
                json.dumps(
                    {
                        "overrides": {
                            "demo-pkg": {
                                "license": "MIT",
                                "evidence": "Verified bundled MIT license",
                            },
                            "known-pkg": {
                                "license": "Apache-2.0",
                                "evidence": "Should not replace known text",
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            merged = inventory.merge_inventory([snapshot], overrides)
            by_name = {row["Name"].casefold().replace("_", "-"): row for row in merged}

            self.assertEqual(by_name["demo-pkg"]["License"], "MIT")
            self.assertIn(
                "Verified bundled MIT license", by_name["demo-pkg"]["LicenseText"]
            )
            self.assertEqual(by_name["known-pkg"]["License"], "Apache-2.0")
            self.assertIn("actual license text", by_name["known-pkg"]["LicenseText"])
            self.assertNotIn(
                "Should not replace known text", by_name["known-pkg"]["LicenseText"]
            )

    def test_rejects_empty_snapshots_and_malformed_records(self) -> None:
        """Reject missing records and records that lack required string fields."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            empty_snapshot = root / "empty.json"
            malformed_snapshot = root / "malformed.json"
            overrides = root / "overrides.json"
            self.write_snapshot(empty_snapshot, [])
            overrides.write_text('{"overrides": {}}', encoding="utf-8")
            self.write_snapshot(
                malformed_snapshot,
                [
                    {
                        "Name": "broken",
                        "Version": "1.0",
                        "License": "MIT",
                        "URL": "https://example.invalid/broken",
                        "LicenseFile": "broken/LICENSE",
                    }
                ],
            )

            with self.assertRaises(ValueError):
                inventory.merge_inventory([empty_snapshot], overrides)
            with self.assertRaises(ValueError):
                inventory.merge_inventory([malformed_snapshot], overrides)
            with self.assertRaises(ValueError):
                inventory.merge_inventory([], overrides)


class TestWriteInventory(unittest.TestCase):
    """Exercise deterministic rendering and failure-safe output updates."""

    def rows(self) -> list[dict[str, str]]:
        """Return unsorted but valid records covering renderer output fields."""
        return [
            {
                "Name": "zeta",
                "Version": "2.0",
                "License": "MIT",
                "URL": "https://example.invalid/zeta",
                "LicenseFile": "zeta/LICENSE",
                "LicenseText": "zeta license body",
            },
            {
                "Name": "alpha",
                "Version": "2.0",
                "License": "Apache-2.0",
                "URL": "https://example.invalid/alpha-2",
                "LicenseFile": "alpha/LICENSE-2",
                "LicenseText": "alpha version two license body",
            },
            {
                "Name": "alpha",
                "Version": "1.0",
                "License": "Apache-2.0",
                "URL": "https://example.invalid/alpha-1",
                "LicenseFile": "alpha/LICENSE-1",
                "LicenseText": "alpha version one license body",
            },
        ]

    def test_writes_every_record_in_license_name_version_order(self) -> None:
        """Render complete JSON, summary, and attribution outputs deterministically."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            inventory.write_inventory(self.rows(), output_directory)

            details = json.loads(
                (output_directory / "details.json").read_text(encoding="utf-8")
            )
            expected_order = [
                ("Apache-2.0", "alpha", "1.0"),
                ("Apache-2.0", "alpha", "2.0"),
                ("MIT", "zeta", "2.0"),
            ]
            actual_order = [
                (row["License"], row["Name"], row["Version"]) for row in details
            ]
            self.assertEqual(actual_order, expected_order)

            summary = (output_directory / "summary.md").read_text(encoding="utf-8")
            attribution = (output_directory / "Third_party_attr.txt").read_text(
                encoding="utf-8"
            )
            summary_rows = [
                [cell.strip() for cell in line.split("|")[1:5]]
                for line in summary.splitlines()
                if line.startswith("| alpha") or line.startswith("| zeta")
            ]
            self.assertEqual(
                [(row[2], row[0], row[1]) for row in summary_rows],
                expected_order,
            )
            for name, version, license_text in (
                ("alpha", "1.0", "alpha version one license body"),
                ("alpha", "2.0", "alpha version two license body"),
                ("zeta", "2.0", "zeta license body"),
            ):
                self.assertIn(name, summary)
                self.assertIn(version, summary)
                self.assertIn(name, attribution)
                self.assertIn(version, attribution)
                self.assertIn(license_text, attribution)
            attribution_order = [
                attribution.index("alpha\n1.0\n"),
                attribution.index("alpha\n2.0\n"),
                attribution.index("zeta\n2.0\n"),
            ]
            self.assertEqual(attribution_order, sorted(attribution_order))

    def test_empty_or_malformed_input_leaves_all_outputs_unchanged(self) -> None:
        """Validate before replacing any public output when input is invalid."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            existing = {
                "summary.md": b"old summary\n",
                "details.json": b"old details\n",
                "Third_party_attr.txt": b"old attribution\n",
            }
            for filename, content in existing.items():
                (output_directory / filename).write_bytes(content)

            malformed: list[dict[str, str]] = [
                {
                    "Name": "broken",
                    "Version": "1.0",
                    "License": "MIT",
                    "URL": "https://example.invalid/broken",
                    "LicenseFile": "broken/LICENSE",
                }
            ]
            for data in ([], malformed):
                with self.subTest(data=data):
                    with self.assertRaises(ValueError):
                        inventory.write_inventory(data, output_directory)
                    self.assertEqual(
                        {
                            filename: (output_directory / filename).read_bytes()
                            for filename in existing
                        },
                        existing,
                    )

    def test_replacement_error_restores_existing_outputs(self) -> None:
        """Roll back already replaced files if a later output replacement fails."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            existing = {
                "summary.md": b"old summary\n",
                "details.json": b"old details\n",
                "Third_party_attr.txt": b"old attribution\n",
            }
            for filename, content in existing.items():
                (output_directory / filename).write_bytes(content)

            real_replace = inventory.os.replace
            failed = False
            observed_prior_replacement = False

            def fail_second_replacement_once(
                source: str | Path, destination: str | Path
            ) -> None:
                nonlocal failed, observed_prior_replacement
                if Path(destination).name == "summary.md" and not failed:
                    failed = True
                    observed_prior_replacement = (
                        output_directory / "details.json"
                    ).read_bytes() != existing["details.json"]
                    raise OSError("injected second replacement failure")
                real_replace(source, destination)

            with patch.object(
                inventory.os, "replace", side_effect=fail_second_replacement_once
            ):
                with self.assertRaisesRegex(
                    OSError, "injected second replacement failure"
                ):
                    inventory.write_inventory(self.rows(), output_directory)

            self.assertTrue(failed)
            self.assertTrue(observed_prior_replacement)
            self.assertEqual(
                {
                    filename: (output_directory / filename).read_bytes()
                    for filename in existing
                },
                existing,
            )


if __name__ == "__main__":
    unittest.main()
