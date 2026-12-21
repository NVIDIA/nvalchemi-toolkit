# Third-party license inventory

These artifacts are generated for open-source legal review. They cover **every**
optional dependency and dependency group, including the mutually-exclusive
extras (`cu12`, `cu13`, `mace`, `uma`).

## Files

| File | Purpose |
|------|---------|
| `summary.md` | Human-readable table: name, version, license, URL (one row per package) |
| `details.json` | Machine-readable; `License` plus the full license text in `LicenseText` |
| `Third_party_attr.txt` | Attribution dump: name / version / license / file / full text |

`pip-licenses` collects the raw inventory once (`--format=json --with-license-file
--with-urls`); the script then renders all three files from that single dataset so
manual license overrides (below) apply consistently everywhere.

## Regenerating

```bash
.licenses/generate_licenses.sh
```

Requires `uv` with `pylock.toml` export/install support (tested with 0.12.0),
Python 3.11+ for the inventory environment (default 3.11), and
Python 3.12 for the isolated `pip-licenses==5.5.1` tool. `uv` can download the
interpreters. The tool and its dependencies are never installed into the
inventory environment. PrettyTable and wcwidth remain because MACE needs them.

This builds a throwaway venv (`.venv-licenses/`), installs frozen `uv.lock`
exports for each compatible extra selection and all dependency groups, and
rewrites the three files above. `pylock.toml` exports retain exact artifact URLs
and hashes, so PyPI and CUDA indexes cannot supply different same-version files;
`--no-deps` prevents installation from resolving dependencies again. This honors
`[tool.uv].exclude-dependencies`, including `ray-haproxy` (GPL-2.0-or-later,
Ray Serve's unused HAProxy ingress). The same exclusions filter reused
environments. `pyproject.toml` and `uv.lock` are never rewritten.

The script prints the package count and unresolved license metadata. The tool
is pinned to the tested 5.x JSON schema: 4.1 lacks `--python`, while 6.0.2 raises
`KeyError: 'license_file'` with the legacy JSON/license-file options.
The renderer recovers bundled mixed-case license filenames (`License.txt`, etc.)
that pip-licenses 5.x misses. Long SPDX expressions remain intact in the summary.
Trailing whitespace is removed consistently from license text in both artifacts
to keep generated files compatible with the repository's pre-commit hooks.

### Why a throwaway, non-functional env?

The extras conflict by design and cannot coexist in a working install:

- `cu12` vs `cu13` — different CUDA toolchains
- `mace` (pins `e3nn==0.4.4`) vs `uma`/fairchem-core (needs `e3nn>=0.5`)
- Distinct locked PyTorch builds for PyPI, CUDA 12 and CUDA 13

For this metadata inventory we do not need a runnable environment.
`uv pip install` does not prune, so installing each
conflict-free group in its own pass accumulates the union of all packages.
Same-named packages settle on the last installed locked version. Versions can
change license terms, so inspect the generated diff after every refresh.

This inventory covers the host platform and selected Python version. It does
not enumerate every version or platform fork in the universal lock. In
particular, the final dependency-group pass selects the base PyPI PyTorch
build. Use `PYTHON` to inspect another supported interpreter. `REUSE_ENV=1` is
for iteration only: untracked packages from an old environment may remain, so
finish a release refresh with a full run without it.

## Fixing missing / unhelpful licenses

Some packages expose no usable SPDX identifier — their `License` metadata is
empty, `UNKNOWN`, or the entire license text (e.g. NVIDIA SDK EULAs). The script
flags these in its output under "still UNKNOWN" / "still full-text".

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
