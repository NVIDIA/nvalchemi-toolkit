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

"""Check the public API and validation behavior of the BYO examples.

A contributor should be able to wire domain-decomposed inference for a new
model using only the public ``nvalchemi.distributed`` surface, touching zero
framework internals. The ``*_byo_*`` examples demonstrate that; this test
fails if one of them reaches into a private module (``_core`` / ``_upstream``
/ ``_chemistry``), which would mean the public API is missing something a
real author needs.

The import check uses a static AST scan. The walkthrough tests stub out
CUDA work and worker validation so they can run on CPU.
"""

from __future__ import annotations

import ast
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from nvalchemi import neighbors
from nvalchemi.distributed import validate
from nvalchemi.distributed.spec import SPEC_MPNN_HALO, MLIPSpec
from nvalchemi.distributed.validate import reference
from nvalchemi.distributed.validate.types import TraceReport

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "distributed"

# Private subpackages of nvalchemi.distributed an example author must never need.
_PRIVATE_MARKERS = ("_core", "_upstream", "_chemistry")


def _byo_example_files() -> list[Path]:
    return sorted(_EXAMPLES_DIR.glob("*_byo_*.py"))


def _private_imports(source: str) -> list[str]:
    """Return the dotted module paths imported from a private internal."""
    tree = ast.parse(source)
    offenders: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names = [node.module]
        for mod in names:
            parts = mod.split(".")
            if any(marker in parts for marker in _PRIVATE_MARKERS):
                offenders.append(mod)
    return offenders


def test_byo_examples_exist() -> None:
    files = _byo_example_files()
    assert files, f"no *_byo_*.py examples found under {_EXAMPLES_DIR}"


@pytest.mark.parametrize("example", _byo_example_files(), ids=lambda p: p.name)
def test_byo_example_imports_only_public_api(example: Path) -> None:
    offenders = _private_imports(example.read_text())
    assert not offenders, (
        f"{example.name} imports framework internals {offenders}; an example "
        "must reach only the public nvalchemi.distributed surface. Promote the "
        "needed symbol to nvalchemi/distributed/__init__.py or ops.py."
    )


@pytest.fixture(
    scope="module",
    params=[
        ("04_byo_pytorch_mpnn.py", "bp_model_spec.json"),
        ("05_byo_graph_transformer.py", "gaussian_pair_spec.json"),
    ],
    ids=["mpnn", "graph-transformer"],
)
def byo_walkthrough(request):
    filename, spec_filename = request.param
    main = runpy.run_path(str(_EXAMPLES_DIR / filename))["main"]
    return main, spec_filename


@pytest.mark.parametrize(
    ("script_file", "validation_ok"),
    [("missing", True), ("stdin", True), ("on-disk", False), ("on-disk", True)],
    ids=["missing-file", "stdin", "failed-validation", "passed-validation"],
)
def test_byo_walkthrough_spec_export(
    byo_walkthrough, script_file, validation_ok, monkeypatch, tmp_path, capsys
):
    main, spec_filename = byo_walkthrough
    scope = main.__globals__
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    if script_file == "missing":
        monkeypatch.delitem(scope, "__file__")
    elif script_file == "stdin":
        monkeypatch.setitem(scope, "__file__", "<stdin>")
    # A real script can validate even when the docs flag is inherited.
    if script_file == "on-disk":
        monkeypatch.setenv("NVALCHEMI_SPHINX_BUILD", "1")
    else:
        monkeypatch.delenv("NVALCHEMI_SPHINX_BUILD", raising=False)

    batch = object()
    wrapper = Mock(return_value={"energy": torch.zeros(1), "forces": torch.zeros(1, 3)})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(scope, "_build_lattice_batch", Mock(return_value=batch))
    monkeypatch.setitem(scope, "_model_factory", Mock(return_value=wrapper))
    monkeypatch.setattr(neighbors, "compute_neighbors", Mock())
    monkeypatch.setattr(reference, "_ensure_neighbors", Mock())

    spec = SPEC_MPNN_HALO
    if "GaussianPairWrapper" in scope:
        wrapper_class = Mock()
        wrapper_class.return_value.cuda.return_value = wrapper
        monkeypatch.setitem(scope, "GaussianPairWrapper", wrapper_class)
        monkeypatch.setitem(scope, "_SPEC_CACHE", None)
        spec = scope["_build_distribution_spec"](wrapper)

    validator = Mock(return_value=TraceReport(ok=validation_ok, spec=spec))
    monkeypatch.setattr(validate, "trace_and_validate", validator)

    spec_path = tmp_path / spec_filename
    if not validation_ok:
        spec_path.write_text("previous successful export")

    main()

    wrapper.assert_called_once_with(batch)
    if script_file != "on-disk":
        validator.assert_not_called()
        assert not spec_path.exists()
        stdout = capsys.readouterr().out
        assert "energy=" in stdout
        assert "to validate across ranks and save the spec" in stdout
    else:
        validator.assert_called_once()
        if validation_ok:
            assert MLIPSpec.load(spec_path).to_dict() == spec.to_dict()
        else:
            assert spec_path.read_text() == "previous successful export"
