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
# the UNION of all package names. Snapshot each pass before a later pass can
# replace a conflicting version. The inventory retains all selected name/version
# pairs for this host and Python, rather than every universal-lock platform fork.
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

# pip-licenses 5.x splits the inspected interpreter's sys.path on whitespace.
# Fail before changing the environment or artifacts instead of collecting [].
if [[ "$REPO_ROOT/$ENV_DIR" =~ [[:space:]] ]]; then
  echo "pip-licenses 5.5.1 requires checkout and ENV_DIR paths without whitespace" >&2
  exit 2
fi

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
# Frozen exports alone do not check new exclusions or other pyproject changes.
# --check refuses a stale lock without rewriting it, before clearing the venv.
echo ">>> checking uv.lock matches pyproject.toml"
uv lock --check --python "$PYTHON"

WORK_DIR="$(mktemp -d)"
REQUIREMENTS="$WORK_DIR/pylock.toml"
RAW_JSON="$WORK_DIR/raw.json"
trap 'rm -f "$WORK_DIR"/*.json "$REQUIREMENTS"; rmdir "$WORK_DIR"' EXIT
SNAPSHOTS=()

# The tool stays isolated; --with-system retains real MACE dependencies such as
# PrettyTable/wcwidth. The collector keeps only pairs in the current lock export.
PL=(uvx --python 3.12 --from "pip-licenses==5.5.1" pip-licenses
    --python "$PY" --with-system)

snapshot() {
  local destination="$WORK_DIR/pass-${#SNAPSHOTS[@]}.json"
  echo ">>> collecting installed licenses before the next installation pass"
  "${PL[@]}" --format=json --with-license-file --with-urls > "$RAW_JSON"
  "$PY" "$SCRIPT_DIR/inventory.py" collect "$RAW_JSON" "$destination" "$REQUIREMENTS"
  SNAPSHOTS+=("$destination")
}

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
  snapshot
done

echo ">>> installing locked dependency groups: ${DEP_GROUPS[*]}"
group_args=()
for g in "${DEP_GROUPS[@]}"; do group_args+=(--group "$g"); done
uv export --frozen --format pylock.toml --no-default-groups --no-emit-project \
  "${group_args[@]}" --output-file "$REQUIREMENTS" > /dev/null
uv pip install --python "$PY" --no-deps \
  --require-hashes -r "$REQUIREMENTS"

snapshot

echo ">>> merging snapshots and rendering all three artifacts"
"$PY" "$SCRIPT_DIR/inventory.py" render "$OUT_DIR" \
  "$OUT_DIR/license-overrides.json" "${SNAPSHOTS[@]}"
