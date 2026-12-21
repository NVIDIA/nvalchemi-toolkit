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

"""Collect complete installed license evidence and render the release inventory."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
import tempfile
import tomllib
from pathlib import Path

_FIELDS = ("Name", "Version", "License", "URL", "LicenseFile", "LicenseText")
# Include published license variants and bundled notice reports, but not source
# code, HTML templates, or activation data whose names merely mention a license.
_DOCUMENT_SUFFIXES = {
    "",
    ".txt",
    ".md",
    ".rst",
    ".text",
    ".json",
    ".apache",
    ".bsd",
    ".mit",
    ".gpl",
    ".lgpl",
    ".agpl",
    ".mpl",
    ".isc",
    ".cc0",
    ".lesser",
    ".unicode",
    ".renv",
}


def _legacy_license_document(path: Path, relative: str) -> bool:
    """Recognize conventional license documents without collecting code/data."""
    name = Path(relative).name.lstrip(".")
    suffix = Path(name).suffix.lower()
    # Numeric suffixes occur in versioned EULAs such as PyArmor's LICENSE.7.
    if suffix not in _DOCUMENT_SUFFIXES and not re.fullmatch(r"\.\d+", suffix):
        return False
    stem = name[: -len(suffix)] if suffix else name
    if not re.fullmatch(
        r"(?:[A-Za-z0-9][A-Za-z0-9._+-]*[-_.])?"
        r"(?:licen[cs]es?|copying|notices?|copyright)"
        r"(?:[-_.][A-Za-z0-9][A-Za-z0-9._+-]*)?",
        stem,
        re.IGNORECASE,
    ):
        return False
    # Keep Unicode documents; reject NUL and other binary control bytes.
    return not any(
        byte < 32 and byte not in (9, 10, 12, 13) for byte in path.read_bytes()
    )


def _name(value: str) -> str:
    """Canonicalize distribution names according to Python packaging rules."""
    return re.sub(r"[-_.]+", "-", value.lower())


def _text(value: str) -> str:
    """Remove trailing whitespace while preserving legal text and indentation."""
    return "\n".join(line.rstrip() for line in value.splitlines()).rstrip("\n")


def _validate_rows(data: object) -> list[dict[str, str]]:
    """Reject empty or malformed collection results before rendering outputs."""
    if not isinstance(data, list) or not data:
        raise ValueError("License inventory must be a nonempty list of package records")
    for row in data:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) for field in _FIELDS
        ):
            raise ValueError(
                "License inventory records require string fields: " + ", ".join(_FIELDS)
            )
        if not row["Name"].strip() or not row["Version"].strip():
            raise ValueError("License inventory records require a name and version")
    return data


def complete_license_files(
    row: dict[str, str], dist: importlib.metadata.Distribution
) -> dict[str, str]:
    """Read all declared and conventionally named license and notice files.

    Parameters
    ----------
    row : dict[str, str]
        A pip-licenses record for the installed distribution.
    dist : importlib.metadata.Distribution
        Installed distribution whose recorded files provide the evidence.

    Returns
    -------
    dict[str, str]
        A copied record with portable paths and labelled complete file texts.
    """
    row = dict(row)
    recorded = {
        Path(dist.locate_file(f)).resolve(): f.as_posix()
        for f in (dist.files or ())
        if Path(dist.locate_file(f)).is_file()
    }
    metadata_paths = {
        path
        for path, relative in recorded.items()
        if Path(relative).name == "METADATA"
        and Path(relative).parent.name.endswith(".dist-info")
    }
    metadata_dirs = {path.parent for path in metadata_paths}
    paths = {
        path
        for path, relative in recorded.items()
        if _legacy_license_document(path, relative)
    }
    for declared in dist.metadata.get_all("License-File", []):
        matches = {
            (base / declared).resolve()
            for directory in metadata_dirs
            for base in (directory, directory / "licenses")
        } & recorded.keys()
        if not matches:
            raise ValueError(
                f"{row['Name']} {row['Version']}: declared license file missing: {declared}"
            )
        paths.update(matches)
    if paths:
        ordered = sorted(paths, key=recorded.__getitem__)
        row["LicenseFile"] = "\n".join(recorded[path] for path in ordered)
        row["LicenseText"] = "\n\n".join(
            f"===== {recorded[path]} =====\n"
            + _text(path.read_text(encoding="utf-8", errors="backslashreplace"))
            for path in ordered
        )
    elif row["LicenseFile"] != "UNKNOWN":
        raise ValueError(
            f"{row['Name']}: collected license file is not in installed RECORD"
        )
    # Some legacy wheels put their own complete grant only in License metadata,
    # while bundled component notices are the only conventionally named files.
    metadata_license = _text(dist.metadata.get("License") or "").strip()
    if _is_fulltext(metadata_license) and " ".join(
        metadata_license.split()
    ) not in " ".join(row["LicenseText"].split()):
        if not metadata_paths:
            raise ValueError(
                f"{row['Name']}: License metadata is not in installed RECORD"
            )
        metadata_file = min(recorded[path] for path in metadata_paths)
        files = set(row["LicenseFile"].splitlines()) - {"", "UNKNOWN"}
        files.add(metadata_file)
        row["LicenseFile"] = "\n".join(sorted(files))
        blocks = [row["LicenseText"]] if row["LicenseText"] != "UNKNOWN" else []
        blocks.append(
            f"===== {metadata_file} (License field) =====\n{metadata_license}"
        )
        row["LicenseText"] = "\n\n".join(blocks)
    return row


def collect_inventory(raw_path: Path, output_path: Path, pylock_path: Path) -> None:
    """Snapshot installed name/version pairs selected by one frozen export.

    Parameters
    ----------
    raw_path : Path
        Raw JSON from the isolated pip-licenses tool.
    output_path : Path
        Temporary destination for the completed snapshot.
    pylock_path : Path
        Frozen export selecting this installation pass.
    """
    raw = _validate_rows(json.loads(raw_path.read_text(encoding="utf-8")))
    lock = tomllib.loads(pylock_path.read_text(encoding="utf-8"))
    allowed = {(_name(p["name"]), p["version"]) for p in lock["packages"]}
    installed = {
        (_name(d.metadata["Name"]), d.version): d
        for d in importlib.metadata.distributions()
        if (_name(d.metadata["Name"]), d.version) in allowed
    }
    rows = {
        (_name(row["Name"]), row["Version"]): row
        for row in raw
        if (_name(row["Name"]), row["Version"]) in allowed
    }
    if not installed or rows.keys() != installed.keys():
        raise ValueError(
            f"Incomplete collection for installation pass; missing: {sorted(installed.keys() - rows.keys())}"
        )
    completed = [
        complete_license_files(rows[key], installed[key]) for key in sorted(rows)
    ]
    output_path.write_text(
        json.dumps(completed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f">>> captured {len(completed)} selected installed name/version pairs")


def _is_fulltext(value: str) -> bool:
    """Distinguish license text from short labels and long SPDX expressions."""
    if "\n" in value:
        return True
    if len(value) <= 60:
        return False
    # Recognize expression structure, including nested groups, without adding
    # an inventory dependency or trying to validate the SPDX identifier list.
    tokens = re.findall(r"[A-Za-z0-9.+:-]+|[()]", value)
    if "".join(tokens) != re.sub(r"\s+", "", value):
        return True
    depth = 0
    expect_operand = True
    expect_exception = False
    allow_with = False
    for part in tokens:
        if part not in {"(", ")", "AND", "OR", "WITH"}:
            identifier = r"[A-Za-z0-9][A-Za-z0-9.-]*\+?"
            if part.startswith(("LicenseRef-", "DocumentRef-")):
                identifier = (
                    r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+"
                )
            if not re.fullmatch(identifier, part):
                return True
        if expect_exception:
            if (
                part in {"(", ")", "AND", "OR", "WITH"}
                or part.startswith(("LicenseRef-", "DocumentRef-"))
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", part)
            ):
                return True
            expect_exception = False
        elif expect_operand:
            if part == "(":
                depth += 1
                continue
            if part in {")", "AND", "OR", "WITH"}:
                return True
            expect_operand = False
            allow_with = True
        elif part in {"AND", "OR"}:
            expect_operand = True
            allow_with = False
        elif part == "WITH" and allow_with:
            expect_exception = True
            allow_with = False
        elif part == ")" and depth:
            depth -= 1
            allow_with = False
        else:
            return True
    return expect_operand or expect_exception or depth != 0


def merge_inventory(
    snapshot_paths: list[Path], overrides_path: Path
) -> list[dict[str, str]]:
    """Merge per-pass evidence without losing conflicting package versions.

    Parameters
    ----------
    snapshot_paths : list[Path]
        Temporary completed snapshots from all installation passes.
    overrides_path : Path
        Evidence-backed manual license determinations.

    Returns
    -------
    list[dict[str, str]]
        Sorted records deduplicated by canonical name and exact version.
    """
    if not snapshot_paths:
        raise ValueError("At least one inventory snapshot is required")
    overrides = {
        _name(name): info
        for name, info in json.loads(overrides_path.read_text(encoding="utf-8"))
        .get("overrides", {})
        .items()
    }
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for snapshot in snapshot_paths:
        for record in _validate_rows(json.loads(snapshot.read_text(encoding="utf-8"))):
            row = {field: record[field] for field in _FIELDS}
            override = overrides.get(_name(row["Name"]))
            if override:
                if not override.get("evidence"):
                    raise ValueError(f"Missing override evidence for {row['Name']}")
                row["License"] = override["license"]
                if row["LicenseText"].strip() == "UNKNOWN":
                    row["LicenseText"] = override["evidence"]
            row["LicenseText"] = _text(row["LicenseText"])
            grouped.setdefault((_name(row["Name"]), row["Version"]), []).append(row)
    merged = []
    for key, records in sorted(grouped.items()):
        licenses = {r["License"].strip() for r in records} - {"", "UNKNOWN"}
        if len(licenses) != 1:
            raise ValueError(
                f"Missing or conflicting license labels for {key}: {sorted(licenses)}"
            )
        license_id = licenses.pop()
        if _is_fulltext(license_id):
            raise ValueError(
                f"Still full-text license label for {key}; add an evidence-backed override"
            )
        row = dict(records[0])
        row["Name"] = min(r["Name"] for r in records)
        row["License"] = license_id
        files = {p for r in records for p in r["LicenseFile"].splitlines()} - {
            "",
            "UNKNOWN",
        }
        texts = {r["LicenseText"] for r in records} - {"", "UNKNOWN"}
        urls = {r["URL"] for r in records} - {"", "UNKNOWN"}
        row["LicenseFile"] = "\n".join(sorted(files)) if files else "UNKNOWN"
        row["LicenseText"] = "\n\n".join(sorted(texts)) if texts else "UNKNOWN"
        row["URL"] = min(urls) if urls else "UNKNOWN"
        merged.append(row)
    return sorted(
        merged, key=lambda r: (r["License"].lower(), _name(r["Name"]), r["Version"])
    )


def write_inventory(data: list[dict[str, str]], out_dir: Path) -> None:
    """Render all artifacts before replacing outputs, rolling back write errors.

    Parameters
    ----------
    data : list[dict[str, str]]
        Validated, completed and merged package records.
    out_dir : Path
        Destination directory for the three public artifacts.
    """
    data = sorted(
        _validate_rows(data),
        key=lambda r: (r["License"].lower(), _name(r["Name"]), r["Version"]),
    )
    columns = ["Name", "Version", "License", "URL"]
    rows = [[r[c] or "UNKNOWN" for c in columns] for r in data]
    widths = [max(len(columns[i]), *(len(r[i]) for r in rows)) for i in range(4)]
    lines = [
        "| " + " | ".join(v[i].ljust(widths[i]) for i in range(4)) + " |"
        for v in [columns, *rows]
    ]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    blocks = [
        "\n".join(
            r[field] or "UNKNOWN"
            for field in ("Name", "Version", "License", "LicenseFile", "LicenseText")
        )
        for r in data
    ]
    contents = {
        "details.json": json.dumps(data, indent=2, sort_keys=True) + "\n",
        "summary.md": "\n".join(lines) + "\n",
        "Third_party_attr.txt": "\n\n".join(blocks) + "\n",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    backups: dict[str, Path] = {}
    retained_backups: set[Path] = set()
    replaced = []
    try:
        for name, content in contents.items():
            destination = out_dir / name
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=out_dir, delete=False
            ) as handle:
                staged[name] = Path(handle.name)
                handle.write(content)
            staged[name].chmod(
                destination.stat().st_mode & 0o777 if destination.exists() else 0o644
            )
            if destination.exists():
                with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as handle:
                    backups[name] = Path(handle.name)
                    handle.write(destination.read_bytes())
                backups[name].chmod(destination.stat().st_mode & 0o777)
        try:
            for name, source in staged.items():
                os.replace(source, out_dir / name)
                replaced.append(name)
        except BaseException as replacement_error:
            recovery_errors = []
            for name in reversed(replaced):
                try:
                    if name in backups:
                        os.replace(backups[name], out_dir / name)
                    else:
                        (out_dir / name).unlink()
                except BaseException as recovery_error:
                    if name in backups:
                        retained_backups.add(backups[name])
                        recovery_errors.append(
                            f"{(out_dir / name).resolve()}: {recovery_error}; "
                            f"original backup retained at {backups[name].resolve()}"
                        )
                    else:
                        recovery_errors.append(
                            f"{(out_dir / name).resolve()}: cannot remove new output: {recovery_error}"
                        )
            if recovery_errors:
                raise RuntimeError(
                    f"Inventory replacement failed: {replacement_error}. "
                    "Recovery incomplete:\n" + "\n".join(recovery_errors)
                ) from replacement_error
            raise
    finally:
        active_error = sys.exception()
        for path in [*staged.values(), *backups.values()]:
            if path not in retained_backups:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    if active_error is None:
                        raise
                    active_error.add_note(
                        f"Could not remove temporary file {path}: {cleanup_error}"
                    )


def main() -> None:
    """Collect one installation pass or merge and render the completed passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect = subparsers.add_parser("collect")
    collect.add_argument("raw", type=Path)
    collect.add_argument("output", type=Path)
    collect.add_argument("pylock", type=Path)
    render = subparsers.add_parser("render")
    render.add_argument("out_dir", type=Path)
    render.add_argument("overrides", type=Path)
    render.add_argument("snapshots", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "collect":
        collect_inventory(args.raw, args.output, args.pylock)
    else:
        data = merge_inventory(args.snapshots, args.overrides)
        write_inventory(data, args.out_dir)
        print(f">>> done: {len(data)} name/version records inventoried")


if __name__ == "__main__":
    main()
