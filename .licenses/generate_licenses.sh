#!/usr/bin/env bash
#
# generate_licenses.sh — build a throwaway venv containing EVERY optional
# dependency + dependency group, then run pip-licenses to regenerate the
# .licenses/ artifacts for open-source legal review.
#
# The extras conflict by design (cu12 vs cu13, mace's e3nn==0.4.4 vs uma's
# e3nn>=0.5, plus distinct locked torch builds). We do NOT need a working
# environment — only complete package+license metadata. `uv pip install` does
# not prune, so installing each conflict-free group in its own pass accumulates
# the UNION of all package names. Same-named conflicting packages settle on the
# last-installed locked version. This is a host-specific inventory, not a
# universal inventory of every platform/Python/version fork in uv.lock.
#
# Usage:
#   .licenses/generate_licenses.sh
#
# Env overrides:
#   PYTHON=3.12            python version for the venv (default 3.11)
#   ENV_DIR=.venv-licenses location of the throwaway venv
#   REUSE_ENV=1            keep an existing venv instead of rebuilding it
#
# Dependency versions and sources come exclusively from uv.lock. Update the
# lock separately to test other versions; version-pins.txt must contain no pins.

set -euo pipefail

# repo root = parent of this script's dir
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-3.11}"
ENV_DIR="${ENV_DIR:-.venv-licenses}"
OUT_DIR=".licenses"
PINS_FILE="$OUT_DIR/version-pins.txt"
PY="$ENV_DIR/bin/python"

# Conflict-free install passes; include the standalone UMA CUDA variants too.
EXTRA_PASSES=(
  "uma aimnet ase pymatgen rdkit tensorboard"
  "mace"
  "uma-cu12"
  "uma-cu13"
  "cu12"
  "cu13"
)
# NB: not "GROUPS" — that is a bash special variable (current user's GIDs).
DEP_GROUPS=(dev build docs distribution)

if [[ -n "$(sed '/^[[:space:]]*#/d; /^[[:space:]]*$/d' "$PINS_FILE")" ]]; then
  echo "version-pins.txt must be empty: update uv.lock separately instead" >&2
  exit 1
fi
REQUIREMENTS="$(mktemp --suffix=.toml "${TMPDIR:-/tmp}/pylock.XXXXXX")"
RAW_JSON="$(mktemp)"
trap 'rm -f "$REQUIREMENTS" "$RAW_JSON"' EXIT

if [[ "${REUSE_ENV:-0}" != "1" ]]; then
  echo ">>> creating fresh venv at $ENV_DIR (python $PYTHON)"
  uv venv --clear "$ENV_DIR" --python "$PYTHON"
fi

# Export each compatible selection without relocking. --no-deps preserves uv's
# exclude-dependencies (notably GPL ray-haproxy) instead of resolving them again.
# pylock retains exact artifact URLs and hashes, including CUDA wheel sources.
for extras in "${EXTRA_PASSES[@]}"; do
  echo ">>> installing locked extras: $extras"
  extra_args=()
  for extra in $extras; do extra_args+=(--extra "$extra"); done
  uv export --frozen --format pylock.toml --no-default-groups --no-emit-project \
    "${extra_args[@]}" --output-file "$REQUIREMENTS" > /dev/null
  uv pip install --python "$PY" --no-deps \
    --require-hashes -r "$REQUIREMENTS"
done

echo ">>> installing locked dependency groups: ${DEP_GROUPS[*]}"
group_args=()
for g in "${DEP_GROUPS[@]}"; do group_args+=(--group "$g"); done
uv export --frozen --format pylock.toml --no-default-groups --no-emit-project \
  "${group_args[@]}" --output-file "$REQUIREMENTS" > /dev/null
uv pip install --python "$PY" --no-deps \
  --require-hashes -r "$REQUIREMENTS"

# Also filter exclusions when reusing an older environment that contains them.
mapfile -t IGNORED_PACKAGES < <("$PY" - <<'PYIGNORE'
import tomllib
with open("pyproject.toml", "rb") as f:
    project = tomllib.load(f)
print(project["project"]["name"])
print("pip-licenses")
for name in project["tool"]["uv"].get("exclude-dependencies", []):
    print(name)
PYIGNORE
)

# pip-licenses runs from an isolated tool env and inspects $PY via --python,
# so pip-licenses' own deps never pollute the inventory.
PL=(uvx --python 3.12 --from "pip-licenses==5.5.1" pip-licenses
    --python "$PY" --with-system --ignore-packages "${IGNORED_PACKAGES[@]}")

# Collect the inventory once (with full license text), then render all three
# artifacts from it so manual license overrides apply consistently everywhere.
echo ">>> collecting package inventory"
"${PL[@]}" --format=json --with-license-file --with-urls > "$RAW_JSON"

echo ">>> rendering summary.md / details.json / Third_party_attr.txt"
OVERRIDES="$OUT_DIR/license-overrides.json" \
"$PY" - "$RAW_JSON" "$OUT_DIR" <<'PYEOF'
import importlib.metadata
import json, os, re, sys

data = json.load(open(sys.argv[1]))
out_dir = sys.argv[2]
norm = lambda n: (n or "").lower().replace("_", "-")

# pip-licenses 5.x matches only uppercase LICENSE/COPYING names. Recover
# bundled mixed-case files (notably NVIDIA's License.txt) before overrides.
for r in data:
    if (r.get("LicenseText") or "UNKNOWN").strip() != "UNKNOWN":
        continue
    dist = importlib.metadata.distribution(r["Name"])
    paths = [dist.locate_file(f) for f in (dist.files or ())
             if re.fullmatch(r"licen[cs]e.*|copying.*", f.name, re.IGNORECASE)]
    paths = sorted(p for p in paths if p.is_file())
    if paths:
        r["LicenseFile"] = "\n".join(str(p) for p in paths)
        r["LicenseText"] = "\n\n".join(
            p.read_text(encoding="utf-8", errors="backslashreplace") for p in paths
        )

# load manual license determinations for packages with no usable SPDX metadata
overrides = {}
ov_path = os.environ.get("OVERRIDES")
if ov_path and os.path.exists(ov_path):
    for name, info in json.load(open(ov_path)).get("overrides", {}).items():
        overrides[norm(name)] = info

applied = []
for r in data:
    o = overrides.get(norm(r["Name"]))
    if not o:
        continue
    r["License"] = o["license"]  # short, scannable identifier
    if (r.get("LicenseText") or "UNKNOWN").strip() == "UNKNOWN":
        r["LicenseText"] = o.get("evidence", o["license"])  # paper trail, no file shipped
    applied.append(r["Name"])

# Keep generated text compatible with whitespace hooks without changing words.
for r in data:
    r["LicenseText"] = "\n".join(
        line.rstrip() for line in r["LicenseText"].splitlines()
    ).rstrip("\n")

data.sort(key=lambda r: (r["License"].lower(), r["Name"].lower()))  # mirror --order=license

# details.json — same schema/formatting pip-licenses emits
with open(os.path.join(out_dir, "details.json"), "w") as f:
    json.dump(data, f, indent=2, sort_keys=True)
    f.write("\n")

# Long SPDX expressions (e.g. torch's) are identifiers, not full license text.
def is_fulltext(v):
    return "\n" in v or (len(v) > 60 and not re.fullmatch(
        r"[A-Za-z0-9.+-]+(?: (?:AND|OR|WITH) [A-Za-z0-9.+-]+)+", v
    ))

# summary.md — one scannable row per package; collapse any remaining full text
def short(v):
    v = (v or "").strip()
    if is_fulltext(v):
        return "<full text — see details.json>"
    return v or "UNKNOWN"
cols = ["Name", "Version", "License", "URL"]
rows = [[r["Name"], r["Version"], short(r["License"]), r.get("URL") or "UNKNOWN"] for r in data]
w = [max(len(cols[i]), *(len(r[i]) for r in rows)) for i in range(4)]
line = lambda v: "| " + " | ".join(v[i].ljust(w[i]) for i in range(4)) + " |"
with open(os.path.join(out_dir, "summary.md"), "w") as f:
    f.write(line(cols) + "\n")
    f.write("|" + "|".join("-" * (w[i] + 2) for i in range(4)) + "|\n")
    for r in rows:
        f.write(line(r) + "\n")

# Third_party_attr.txt — plain-vertical attribution dump (full license text)
field = lambda v: v if (v or "").strip() else "UNKNOWN"
blocks = ["\n".join([r["Name"], r["Version"], field(r["License"]),
                     field(r.get("LicenseFile")), field(r.get("LicenseText"))])
          for r in data]
with open(os.path.join(out_dir, "Third_party_attr.txt"), "w") as f:
    f.write("\n\n".join(blocks) + "\n")

# reviewer report — flag anything still unresolved so it can be added to overrides
print(f">>> done: {len(data)} packages inventoried; {len(applied)} override(s) applied")
unknown = [r for r in data if (r["License"] or "UNKNOWN").strip() == "UNKNOWN"]
fulltext = [r for r in data if is_fulltext(r["License"])]
if unknown:
    print(">>> still UNKNOWN (add to license-overrides.json):")
    for r in unknown: print(f"      {r['Name']} {r['Version']}")
if fulltext:
    print(">>> still full-text, not an SPDX id (add to license-overrides.json):")
    for r in fulltext: print(f"      {r['Name']} {r['Version']}")
PYEOF
