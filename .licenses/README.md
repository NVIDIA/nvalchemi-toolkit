# Third-party license inventory

These artifacts are generated for open-source legal review. They cover **every**
optional dependency and dependency group, including the mutually-exclusive
extras (`cu12`, `cu13`, `mace`, `uma`), for the current host and selected
Python interpreter. Every name/version installed by those passes is retained.

## Files

| File | Purpose |
|------|---------|
| `summary.md` | Human-readable table: name, version, license, URL (one row per name/version) |
| `details.json` | Machine-readable; `License` plus the full license text in `LicenseText` |
| `Third_party_attr.txt` | Attribution dump: name / version / license / file / full text |

After each installation pass, isolated `pip-licenses` collects the raw inventory
(`--format=json --with-license-file --with-urls`). `inventory.py` completes the
file evidence against the installed distribution before the next pass can
replace it. The snapshots are merged by canonical name and exact version, then
all three files are rendered from that dataset with the same license overrides.

## Regenerating

```bash
.licenses/generate_licenses.sh
```

Requires `uv` with `pylock.toml` export/install support (tested with 0.12.0),
Python 3.11+ for the inventory environment (default 3.11), and
Python 3.12 for the isolated `pip-licenses==5.5.1` tool. The checkout and
`ENV_DIR` paths must contain no whitespace: the script rejects them before
changing any environment or output because pip-licenses 5.x splits inspected
search paths on whitespace. `uv` can download the interpreters. The tool and its dependencies are never installed into the
inventory environment. PrettyTable and wcwidth remain because MACE needs them.

This builds a throwaway venv (`.venv-licenses/`), installs frozen `uv.lock`
exports for each compatible extra selection and all dependency groups, and
rewrites the three files above. Before creating or clearing the environment,
`uv lock --check --python "$PYTHON"` verifies that the lock reflects the current
project requirements and exclusions. A stale lock fails without rewriting
`uv.lock` or changing the environment or artifacts.

`pylock.toml` exports retain exact artifact URLs
and hashes, so PyPI and CUDA indexes cannot supply different same-version files;
`--no-deps` prevents installation from resolving dependencies again. This honors
`[tool.uv].exclude-dependencies`, including `ray-haproxy` (GPL-2.0-or-later,
Ray Serve's unused HAProxy ingress). Each snapshot keeps only installed
name/version pairs in its frozen export, including when reusing an environment.
`pyproject.toml` and `uv.lock` are never rewritten.

The script prints the package count and unresolved license metadata. The tool
is pinned to the tested 5.x JSON schema: 4.1 lacks `--python`, while 6.0.2 raises
`KeyError: 'license_file'` with the legacy JSON/license-file options.
`inventory.py` retains every recorded `License-File` declaration, regardless of
its filename or extension. For files without declarations, fallback collection
requires a conventional LICENSE, COPYING, COPYRIGHT or NOTICE document name
(including mixed-case, prefixed and nested names) and a supported document
suffix. Source-code and HTML suffixes are excluded, and fallback files with
binary control bytes are rejected. This removes the Python license registry,
PyArmor helper/activation data and Sphinx HTML template from the evidence.

The fallback retains real legacy notices such as Babel's `LICENSE.unicode`,
PyArmor's `LICENSE.7` / `LICENSE-ZH.7`, Jupyter `third-party-licenses.json` reports,
and pre-commit's MIT `empty_template_LICENSE.renv`. Unconventional files need a
package `License-File` declaration rather than guessing from arbitrary names.
Missing declared files fail the run. File paths are relative
to site-packages, and every text block identifies its corresponding file.
Long SPDX expressions remain intact in the summary.
Grouped and nested expressions and `WITH` exceptions are recognized without
validating identifiers against a fixed SPDX license list. Complete legacy
`License` metadata is also retained, with the `METADATA` filename and field
identified, when its text is absent from the collected files. This preserves a
package's own grant even when its only license file describes a bundled component.
Trailing whitespace is removed consistently from license text in both artifacts
to keep generated files compatible with the repository's pre-commit hooks.

Empty or malformed snapshots and unresolved/conflicting license labels fail
before replacing the public artifacts. All three files are rendered and staged
first; replacement errors restore already replaced files from backups. If a
restoration also fails, other restorations are still attempted. The error
identifies the affected output and the absolute path of its retained original
backup; that backup is not deleted by cleanup. Restore it to the reported
output path after resolving the filesystem error. An output may remain new
until this manual recovery succeeds.

### Why a throwaway, non-functional env?

The extras conflict by design and cannot coexist in a working install:

- `cu12` vs `cu13` — different CUDA toolchains
- `mace` (pins `e3nn==0.4.4`) vs `uma`/fairchem-core (needs `e3nn>=0.5`)
- Distinct locked PyTorch builds for PyPI, CUDA 12 and CUDA 13

For this metadata inventory we do not need a runnable environment.
`uv pip install` does not prune, so installing each
conflict-free group in its own pass accumulates the union of all packages.
Each pass is captured immediately. Conflicting versions such as MACE's
`e3nn==0.4.4` and UMA's newer e3nn, plus PyPI/CUDA Torch builds, remain separate
records. Repeated name/version pairs are merged without discarding distinct
license evidence. Conflicting license labels require an explicit determination
rather than silently selecting a later value.

This inventory covers the host platform and selected Python version. It does
not enumerate platform or Python forks that no pass selects on this host.
Use `PYTHON` to inspect another supported interpreter. `REUSE_ENV=1` is for
iteration; finish a release refresh with a full run without it.

## Fixing missing / unhelpful licenses

Some packages expose no usable SPDX identifier — their `License` metadata is
empty, `UNKNOWN`, or the entire license text (e.g. NVIDIA SDK EULAs). The script
rejects unresolved or full-text license labels before updating any output.

Record the correct license in `license-overrides.json` and rerun; the override
is applied to all three files. The full license text (when shipped) is preserved
in `details.json`/`Third_party_attr.txt` regardless. Each entry carries an
`evidence` field documenting how the license was determined (bundled LICENSE
file, EULA URL, etc.) — keep this current for the legal audit trail.

```json
{
  "overrides": {
    "torch-ema": { "license": "MIT", "evidence": "bundled LICENSE: MIT text" }
  }
}
```

## Dependency versions

Versions and sources come exclusively from `uv.lock`. To test other versions,
update the lock separately before regenerating. The legacy `version-pins.txt`
file must contain only comments or blank lines; nonempty pins fail explicitly
because uv's `pylock.toml` installer does not accept additional constraints.

## Overrides

```bash
PYTHON=3.12 .licenses/generate_licenses.sh   # change interpreter version
REUSE_ENV=1 .licenses/generate_licenses.sh   # skip the venv rebuild
```

## Regression checks

```bash
python -m unittest discover -s .licenses -p test_inventory.py
```

These cover complete multi-file notices, version retention, portable paths, and
rejecting non-license fallback files, rejecting stale locks before environment
changes, preserving outputs after ordinary failures, and retaining recoverable
backups if restoration itself fails.
