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
"""Tests for UMAWrapper (fairchem-core predict-unit wrapper).

Organised in tiers:

* **Structural tests** (``Test*`` classes using ``_Mock*`` predict units)
  exercise ``adapt_input`` / ``adapt_output`` / forward composition,
  task-name validation, and model-config correctness — no checkpoint
  needed, fast, always run when ``fairchem-core`` is importable.
* **Distribution-spec tests** (``TestMLIPSpec``) assert the domain-
  decomposition halo policy and custom-op registration carried on the
  wrapper's ``distribution_spec`` — also mock-only, no checkpoint.
* **Checkpoint tests** load a real fairchem checkpoint (default
  ``uma-s-1p1``, override via ``NVALCHEMI_UMA_CKPT`` / ``NVALCHEMI_UMA_DEVICE``)
  and cover forward-equivalence vs ``FAIRChemCalculator``, charged-input
  response, periodic OMol stress equivalence, NVE energy conservation
  (``@slow``), and the turbo / ``torch.compile`` device path (``@slow``, CUDA
  only). They skip cleanly when the gated checkpoint cannot be downloaded.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip(
    "fairchem.core", reason="fairchem-core not installed; skipping UMA tests"
)

from ase import Atoms  # noqa: E402
from ase.build import bulk, molecule  # noqa: E402
from fairchem.core.datasets.atomic_data import AtomicData as FCAtomicData  # noqa: E402

from nvalchemi.data import AtomicData, Batch  # noqa: E402
from nvalchemi.dynamics.hooks._utils import kinetic_energy_per_graph  # noqa: E402
from nvalchemi.dynamics.integrators.nve import NVE  # noqa: E402
from nvalchemi.models.base import NeighborListFormat  # noqa: E402
from nvalchemi.models.uma import (  # noqa: E402
    _UMA_TASKS,
    UMAWrapper,
    _distributed_edgewise_gather,
    _distributed_partition_graph,
)

_CKPT = os.environ.get("NVALCHEMI_UMA_CKPT", "uma-s-1p1")
_DEVICE = os.environ.get(
    "NVALCHEMI_UMA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
)


# ===========================================================================
# Structural tests — mock predict unit, no checkpoint
# ===========================================================================


class _MockInferenceSettings:
    base_precision_dtype = torch.float32
    external_graph_gen = False


class _MockBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.r_max = torch.tensor(6.0)
        self.sph_feature_size = 16  # (lmax+1)² with lmax=3
        self.sphere_channels = 128
        # A trainable weight so the train/freeze flag is observable in tests.
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, data: FCAtomicData) -> dict:
        n = data.pos.shape[0]
        return {
            "embedding": torch.zeros(
                n,
                self.sph_feature_size,
                self.sphere_channels,
                dtype=data.pos.dtype,
                device=data.pos.device,
            ),
            "batch": data.batch,
        }


class _MockInnerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _MockBackbone()


class _MockModelWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.module = _MockInnerModel()


class _MockPredictUnit:
    """Minimal stand-in for ``fairchem.core.units.mlip_unit.MLIPPredictUnit``.

    Records the ``FCAtomicData`` handed to ``predict`` so tests can
    inspect the tensor-native conversion. Returns a synthetic
    energy/forces dict matching the prediction schema.
    """

    def __init__(self, supported_tasks: list[str] | None = None) -> None:
        if supported_tasks is None:
            supported_tasks = list(_UMA_TASKS)
        self.dataset_to_tasks = {t: [] for t in supported_tasks}
        self.inference_settings = _MockInferenceSettings()
        self.model = _MockModelWrapper()
        self.last_data: FCAtomicData | None = None

    def predict(self, data: FCAtomicData, undo_element_references: bool = True) -> dict:
        self.last_data = data
        n_graphs = data.num_graphs
        n_atoms = data.pos.shape[0]
        # Differentiable energy = sum of per-atom position L2 norms,
        # grouped by graph. Lets autograd tests through (forces != 0).
        norms = data.pos.pow(2).sum(dim=-1).clamp(min=1e-8).sqrt()
        energy = torch.zeros(n_graphs, dtype=data.pos.dtype, device=data.pos.device)
        energy.scatter_add_(0, data.batch, norms)
        return {
            "energy": energy,
            "forces": torch.zeros(
                n_atoms, 3, dtype=data.pos.dtype, device=data.pos.device
            ),
        }


@pytest.fixture
def mock_pu() -> _MockPredictUnit:
    return _MockPredictUnit()


@pytest.fixture
def mock_omol(mock_pu) -> UMAWrapper:
    return UMAWrapper(mock_pu, task_name="omol")


@pytest.fixture
def mock_omat(mock_pu) -> UMAWrapper:
    return UMAWrapper(mock_pu, task_name="omat")


def _make_propane() -> AtomicData:
    """Propane C3H8 — 11 atoms, molecular (no PBC)."""
    positions = torch.tensor(
        [
            [0.0000, 0.0000, 0.0000],
            [1.5260, 0.0000, 0.0000],
            [2.0330, 1.4360, 0.0000],
            [-0.5093, 1.0222, 0.0000],
            [-0.5093, -0.5111, 0.8853],
            [-0.5093, -0.5111, -0.8853],
            [2.0319, -0.5111, 0.8853],
            [2.0319, -0.5111, -0.8853],
            [3.1193, 1.4360, 0.0000],
            [1.6763, 1.9471, 0.8853],
            [1.6763, 1.9471, -0.8853],
        ],
        dtype=torch.float32,
    )
    numbers = torch.tensor([6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    return AtomicData(positions=positions, atomic_numbers=numbers)


def _make_periodic_cu() -> AtomicData:
    """Cubic Cu cell (1 atom per cell, a=3.615 Å) — minimal periodic system."""
    a = 3.615
    positions = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    numbers = torch.tensor([29], dtype=torch.long)
    cell = (torch.eye(3, dtype=torch.float32) * a).unsqueeze(0)
    pbc = torch.tensor([[True, True, True]])
    return AtomicData(positions=positions, atomic_numbers=numbers, cell=cell, pbc=pbc)


class TestConstruction:
    def test_invalid_task_name_raises(self, mock_pu):
        with pytest.raises(ValueError, match="task_name"):
            UMAWrapper(mock_pu, task_name="not_a_task")

    def test_unsupported_checkpoint_task_raises(self):
        # A predict unit that only ships the omol head.
        pu = _MockPredictUnit(supported_tasks=["omol"])
        with pytest.raises(ValueError, match="does not ship"):
            UMAWrapper(pu, task_name="omat")

    def test_task_stored(self, mock_omol):
        assert mock_omol.task_name == "omol"

    def test_cutoff_from_backbone(self, mock_omol):
        assert math.isclose(mock_omol.cutoff, 6.0, abs_tol=1e-6)

    def test_inference_freezes_weights(self, mock_omol):
        """train=False (default) freezes the underlying weights for inference."""
        params = list(mock_omol.predict_unit.model.parameters())
        assert params and all(not p.requires_grad for p in params)
        assert mock_omol.training is False

    def test_train_keeps_weights_trainable(self, mock_pu):
        """train=True leaves weights trainable/exposed for fine-tuning."""
        w = UMAWrapper(mock_pu, task_name="omol", train=True)
        assert any(p.requires_grad for p in w.predict_unit.model.parameters())
        assert w.training is True

    @pytest.fixture(params=["registry", "path"])
    def checkpoint_loader(self, mock_pu, tmp_path, request):
        from fairchem.core.calculate import pretrained_mlip

        registered = request.param == "registry"
        name_or_path = "uma-test"
        if registered:
            available_models = ["uma-test"]
        else:
            name_or_path = tmp_path / "uma-test.pt"
            name_or_path.touch()
            available_models = []

        with (
            patch.object(pretrained_mlip, "available_models", available_models),
            patch.object(
                pretrained_mlip, "get_predict_unit", return_value=mock_pu
            ) as get_predict_unit,
            patch(
                "fairchem.core.units.mlip_unit.load_predict_unit",
                return_value=mock_pu,
            ) as load_predict_unit,
        ):
            loader = get_predict_unit if registered else load_predict_unit
            yield name_or_path, loader

        unused_loader = load_predict_unit if registered else get_predict_unit
        unused_loader.assert_not_called()

    @pytest.mark.parametrize("task_name", ["omat", "omol"])
    @pytest.mark.parametrize(
        ("registry_generation", "requested", "expected"),
        [
            ("legacy", None, "default"),
            ("legacy", "turbo", "turbo"),
            ("current", None, "high-precision"),
            ("current", "default", "high-precision"),
            ("current", "turbo", "multigpu"),
            ("current", "batch", "batch"),
            ("current", "nitro", "nitro"),
            ("current", "multigpu", "multigpu"),
            ("current", "traineval", "traineval"),
        ],
    )
    def test_from_checkpoint_resolves_toolkit_presets(
        self, checkpoint_loader, registry_generation, requested, expected, task_name
    ):
        from fairchem.core.units.mlip_unit.api import inference

        names = (
            ("default", "batch", "traineval", "turbo")
            if registry_generation == "legacy"
            else (
                "default",
                "batch",
                "traineval",
                "high-precision",
                "multigpu",
                "nitro",
            )
        )
        presets = {
            name: SimpleNamespace(predict_untrained_stress={"omc"}) for name in names
        }
        name_or_path, loader = checkpoint_loader
        overrides = {"model_config": {"some_setting": True}}
        checkpoint_options = (
            {} if requested is None else {"inference_settings": requested}
        )

        with (
            patch.object(inference, "NAME_TO_INFERENCE_SETTING", presets),
            patch.object(
                inference, "guess_inference_settings", side_effect=presets.__getitem__
            ) as guess_settings,
        ):
            UMAWrapper.from_checkpoint(
                name_or_path,
                task_name=task_name,
                device=torch.device("cpu"),
                overrides=overrides,
                **checkpoint_options,
            )

        if task_name == "omol":
            guess_settings.assert_called_once_with(expected)
            configured = loader.call_args.kwargs["inference_settings"]
            assert configured is not presets[expected]
            assert configured.predict_untrained_stress == {"omc", "omol"}
            assert presets[expected].predict_untrained_stress == {"omc"}
        else:
            guess_settings.assert_not_called()
            configured = expected

        loader.assert_called_once_with(
            str(name_or_path),
            inference_settings=configured,
            overrides=overrides,
            device="cpu",
        )
        assert loader.call_args.kwargs["overrides"] is overrides

    @pytest.mark.parametrize(("preset", "tf32"), [("default", False), ("turbo", True)])
    def test_from_checkpoint_preserves_installed_fairchem_preset_semantics(
        self, checkpoint_loader, preset, tf32
    ):
        name_or_path, loader = checkpoint_loader

        UMAWrapper.from_checkpoint(
            name_or_path, task_name="omol", inference_settings=preset
        )

        loader.assert_called_once()
        settings = loader.call_args.kwargs["inference_settings"]
        assert settings.compile is True
        assert settings.merge_mole is True
        assert settings.base_precision_dtype == torch.float32
        assert settings.tf32 is tf32
        assert getattr(settings, "nitro", False) is False

    @pytest.mark.parametrize("preset", [True, False], ids=["preset", "settings-object"])
    def test_from_checkpoint_copies_settings_and_enables_omol_stress(
        self, checkpoint_loader, preset
    ):
        from fairchem.core.units.mlip_unit.api import inference

        name_or_path, loader = checkpoint_loader
        shared_settings = SimpleNamespace(
            compile=True,
            merge_mole=True,
            tf32=True,
            predict_untrained_stress={"omc"},
        )
        settings = "batch" if preset else shared_settings

        with patch.object(
            inference, "guess_inference_settings", return_value=shared_settings
        ) as guess_settings:
            UMAWrapper.from_checkpoint(
                name_or_path, inference_settings=settings, task_name="omol"
            )

        loader.assert_called_once()
        configured = loader.call_args.kwargs["inference_settings"]
        assert configured is not shared_settings
        assert configured.predict_untrained_stress == {"omc", "omol"}
        assert (configured.compile, configured.merge_mole, configured.tf32) == (
            True,
            True,
            True,
        )
        assert shared_settings.predict_untrained_stress == {"omc"}
        if preset:
            guess_settings.assert_called_once_with("batch")
        else:
            guess_settings.assert_not_called()

    @pytest.mark.parametrize("task_name", ["omat", "omol"])
    def test_from_checkpoint_preserves_fairchem_preset_errors(
        self, checkpoint_loader, task_name
    ):
        from fairchem.core.units.mlip_unit.api import inference

        name_or_path, loader = checkpoint_loader
        error = ValueError("unrecognized FairChem preset")
        loader.side_effect = error
        with (
            patch.object(
                inference, "guess_inference_settings", side_effect=error
            ) as guess,
            pytest.raises(ValueError, match="unrecognized FairChem preset") as raised,
        ):
            UMAWrapper.from_checkpoint(
                name_or_path, inference_settings="unknown", task_name=task_name
            )

        assert raised.value is error
        if task_name == "omol":
            guess.assert_called_once_with("unknown")
            loader.assert_not_called()
        else:
            guess.assert_not_called()
            assert loader.call_args.kwargs["inference_settings"] == "unknown"


class TestModelConfig:
    def test_omol_active_outputs(self, mock_omol):
        config = mock_omol.model_config
        assert config.outputs >= {"energy", "forces", "stress"}
        assert config.active_outputs >= {"energy", "forces", "stress"}
        assert config.autograd_outputs >= {"forces", "stress"}
        assert config.needs_pbc is False
        assert config.required_inputs == frozenset()
        assert config.optional_inputs == frozenset({"cell", "charge", "spin", "tags"})

    def test_omat_active_outputs(self, mock_omat):
        active = mock_omat.model_config.active_outputs
        assert active >= {"energy", "forces", "stress"}

    def test_needs_pbc_by_task(self, mock_omol, mock_omat):
        assert mock_omol.model_config.needs_pbc is False
        assert mock_omat.model_config.needs_pbc is True

    def test_supports_pbc_always(self, mock_omol, mock_omat):
        assert mock_omol.model_config.supports_pbc is True
        assert mock_omat.model_config.supports_pbc is True

    def test_neighbor_config(self, mock_omol):
        nc = mock_omol.model_config.neighbor_config
        assert nc.cutoff == mock_omol.cutoff
        assert nc.format is NeighborListFormat.COO
        assert nc.half_list is False

    def test_autograd_forces(self, mock_omol):
        assert "forces" in mock_omol.model_config.autograd_outputs
        assert "positions" in mock_omol.model_config.autograd_inputs

    def test_autograd_stress_for_periodic(self, mock_omat):
        assert "stress" in mock_omat.model_config.autograd_outputs


class TestAdaptInput:
    def test_omol_missing_cell_and_pbc_defaults_to_molecule(self, mock_omol):
        data = AtomicData.from_atoms(molecule("H2O"))
        assert data.cell is None
        assert data.pbc is None

        fc = mock_omol.adapt_input(data)

        assert isinstance(fc, FCAtomicData)
        assert fc.pos.shape == (3, 3)
        assert fc.atomic_numbers.shape == (3,)
        assert fc.natoms.tolist() == [3]
        assert fc.cell.shape == (1, 3, 3)
        assert fc.pbc.shape == (1, 3)
        assert torch.count_nonzero(fc.cell).item() == 0
        assert fc.pbc.any().item() is False
        assert fc.edge_index.shape == (2, 0)
        assert fc.nedges.tolist() == [0]
        assert fc.charge.tolist() == [0]  # default for omol
        assert fc.spin.tolist() == [1]  # OMol default multiplicity = singlet
        assert fc.dataset == ["omol"]

    def test_omol_cell_without_pbc_defaults_to_periodic(self, mock_omol):
        cell = (torch.eye(3, dtype=torch.float32) * 3.615).unsqueeze(0)
        data = AtomicData(
            positions=torch.zeros(1, 3),
            atomic_numbers=torch.tensor([29]),
            cell=cell,
        )

        fc = mock_omol.adapt_input(data)

        torch.testing.assert_close(fc.cell, cell)
        assert fc.pbc.all().item() is True

    def test_omol_explicit_cell_and_pbc_are_preserved(self, mock_omol):
        cell = (torch.eye(3, dtype=torch.float32) * 4.0).unsqueeze(0)
        pbc = torch.tensor([[True, False, True]])
        data = AtomicData(
            positions=torch.zeros(1, 3),
            atomic_numbers=torch.tensor([6]),
            cell=cell,
            pbc=pbc,
        )

        fc = mock_omol.adapt_input(data)

        torch.testing.assert_close(fc.cell, cell)
        torch.testing.assert_close(fc.pbc, pbc)
        assert fc.spin.tolist() == [1]
        assert fc.charge.tolist() == [0]

    def test_periodic_single_system(self, mock_omat):
        batch = Batch.from_data_list([_make_periodic_cu()])
        fc = mock_omat.adapt_input(batch)
        # Periodic heads ignore spin; default stays 0.
        assert fc.spin.tolist() == [0]

        assert fc.pos.shape == (1, 3)
        assert fc.cell.shape == (1, 3, 3)
        assert fc.pbc.all().item() is True
        assert fc.dataset == ["omat"]

    def test_multi_system_batch(self, mock_omol):
        batch = Batch.from_data_list([_make_propane(), _make_propane()])
        fc = mock_omol.adapt_input(batch)

        assert fc.pos.shape == (22, 3)
        assert fc.natoms.tolist() == [11, 11]
        assert fc.batch.tolist() == [0] * 11 + [1] * 11
        assert len(fc.dataset) == 2
        assert fc.dataset == ["omol", "omol"]

    def test_accepts_atomicdata_directly(self, mock_omol):
        fc = mock_omol.adapt_input(_make_propane())
        assert fc.num_graphs == 1
        assert fc.pos.shape == (11, 3)

    def test_preserves_device(self, mock_pu):
        """adapt_input must keep tensors on data.positions.device."""
        w = UMAWrapper(mock_pu, task_name="omol")
        data = _make_propane()
        # CPU-only test; device preservation is the invariant.
        fc = w.adapt_input(data)
        assert fc.pos.device == data.positions.device
        assert fc.atomic_numbers.device == data.positions.device
        assert fc.batch.device == data.positions.device

    def test_preserves_gradient_flow(self, mock_omol):
        """positions with requires_grad should flow into the FC AtomicData."""
        data = _make_propane()
        data.positions.requires_grad_(True)
        fc = mock_omol.adapt_input(data)
        # Tensor-native: pos is the same storage (dtype conversion is
        # identity for matching dtypes), so requires_grad carries.
        assert fc.pos.requires_grad

    def test_target_dtype_cast(self, mock_pu):
        """When predict_unit declares fp32, input fp64 positions cast down."""
        mock_pu.inference_settings.base_precision_dtype = torch.float32
        w = UMAWrapper(mock_pu, task_name="omol")
        data = AtomicData(
            positions=torch.randn(5, 3, dtype=torch.float64),
            atomic_numbers=torch.tensor([6, 1, 1, 1, 1], dtype=torch.long),
        )
        fc = w.adapt_input(data)
        assert fc.pos.dtype == torch.float32
        assert fc.cell.dtype == torch.float32

    def test_passes_explicit_charge_spin(self, mock_pu):
        w = UMAWrapper(mock_pu, task_name="omol")
        data = _make_propane()
        # Batch-level charge/spin should flow through.
        batch = Batch.from_data_list([data])
        batch.charge = torch.tensor([-1], dtype=torch.long)
        batch.spin = torch.tensor([2], dtype=torch.long)
        fc = w.adapt_input(batch)
        assert fc.charge.tolist() == [-1]
        assert fc.spin.tolist() == [2]

    def test_passes_tags(self, mock_pu):
        """Per-atom atom_categories (fairchem tags, e.g. OC20/ODAC) pass through."""
        w = UMAWrapper(mock_pu, task_name="oc20")
        data = AtomicData(
            positions=torch.zeros(4, 3),
            atomic_numbers=torch.tensor([1, 1, 1, 1], dtype=torch.long),
            atom_categories=torch.tensor([0, 1, 2, 1], dtype=torch.long),
        )
        fc = w.adapt_input(data)
        assert fc.tags.tolist() == [0, 1, 2, 1]

    def test_tags_default_zero(self, mock_omol):
        """Without atom_categories, the adapter fills tags with zeros."""
        fc = mock_omol.adapt_input(_make_propane())
        assert fc.tags.tolist() == [0] * 11


class TestAdaptOutput:
    def test_molecular_energy_forces(self, mock_omol):
        raw = {
            "energy": torch.tensor([1.5]),
            "forces": torch.zeros(5, 3),
        }
        out = mock_omol.adapt_output(raw)
        assert "energy" in out and "forces" in out
        # Ensure per-system 2D shape.
        assert out["energy"].shape == (1, 1)
        assert "stress" not in out

    def test_energy_already_2d(self, mock_omol):
        raw = {
            "energy": torch.tensor([[1.5]]),
            "forces": torch.zeros(5, 3),
        }
        out = mock_omol.adapt_output(raw)
        assert out["energy"].shape == (1, 1)

    def test_periodic_stress_shape(self, mock_omat):
        raw = {
            "energy": torch.tensor([1.5]),
            "forces": torch.zeros(1, 3),
            "stress": torch.zeros(1, 3, 3),
        }
        out = mock_omat.adapt_output(raw)
        assert out["stress"].shape == (1, 3, 3)

    def test_stress_reshape_and_cast_to_base_precision(self, mock_omat):
        mock_omat.predict_unit.inference_settings.base_precision_dtype = torch.float32
        raw = {
            "energy": torch.tensor([1.5]),
            "forces": torch.zeros(1, 3),
            "stress": torch.full((1, 9), 0.25, dtype=torch.float64),
        }

        out = mock_omat.adapt_output(raw)

        assert out["stress"].shape == (1, 3, 3)
        assert out["stress"].dtype == torch.float32
        torch.testing.assert_close(out["stress"], torch.full((1, 3, 3), 0.25))

    def test_missing_active_stress_remains_absent(self, mock_omol):
        raw = {
            "energy": torch.tensor([1.5]),
            "forces": torch.zeros(5, 3),
        }

        out = mock_omol.adapt_output(raw)

        assert "stress" not in out

    def test_omol_adapt_output_without_data_keeps_stress(self, mock_omol):
        raw = {
            "energy": torch.tensor([1.5]),
            "forces": torch.zeros(1, 3),
            "stress": torch.full((1, 9), 0.25, dtype=torch.float64),
        }

        out = mock_omol.adapt_output(raw)

        assert out["stress"].shape == (1, 3, 3)
        assert out["stress"].dtype == torch.float32

    def test_stress_flat_reshape(self, mock_omat):
        """fairchem sometimes returns stress flattened to (B, 9)."""
        raw = {
            "energy": torch.tensor([1.5]),
            "forces": torch.zeros(1, 3),
            "stress": torch.zeros(1, 9),
        }
        out = mock_omat.adapt_output(raw)
        assert out["stress"].shape == (1, 3, 3)


class TestForward:
    def test_composes(self, mock_omol):
        batch = Batch.from_data_list([_make_propane()])
        out = mock_omol(batch)
        assert "energy" in out and "forces" in out
        assert out["energy"].shape == (1, 1)
        assert out["forces"].shape == (11, 3)

    def test_records_input_at_predict(self, mock_omol, mock_pu):
        batch = Batch.from_data_list([_make_propane()])
        mock_omol(batch)
        assert mock_pu.last_data is not None
        assert isinstance(mock_pu.last_data, FCAtomicData)
        assert mock_pu.last_data.pos.shape == (11, 3)

    def test_batched(self, mock_omol):
        batch = Batch.from_data_list([_make_propane(), _make_propane()])
        out = mock_omol(batch)
        assert out["energy"].shape == (2, 1)
        assert out["forces"].shape == (22, 3)

    def test_cellless_then_periodic_omol_forward_without_config_mutation(self, mock_pu):
        def predict(data, undo_element_references=True):
            return {
                "energy": torch.ones(data.num_graphs, dtype=data.pos.dtype),
                "forces": torch.zeros_like(data.pos),
                "stress": torch.ones(data.num_graphs, 9, dtype=torch.float64),
            }

        mock_pu.predict = Mock(side_effect=predict)
        wrapper = UMAWrapper(mock_pu, task_name="omol")
        active_outputs = set(wrapper.model_config.active_outputs)
        outputs = wrapper.model_config.outputs

        molecular = AtomicData.from_atoms(molecule("H2O"))
        molecular_out = wrapper(molecular)
        assert "stress" not in molecular_out
        assert torch.isfinite(molecular_out["energy"]).all()
        assert torch.isfinite(molecular_out["forces"]).all()
        assert wrapper.model_config.active_outputs == active_outputs

        cell = (torch.eye(3, dtype=torch.float32) * 3.615).unsqueeze(0)
        periodic = AtomicData(
            positions=torch.zeros(1, 3),
            atomic_numbers=torch.tensor([29]),
            cell=cell,
        )
        periodic_out = wrapper(periodic)
        assert periodic_out["stress"].shape == (1, 3, 3)
        assert periodic_out["stress"].dtype == torch.float32
        assert wrapper.model_config.active_outputs == active_outputs
        assert wrapper.model_config.outputs == outputs

    @pytest.mark.parametrize("graph_padding", [False, True])
    def test_compile_shape_policy_tracks_graph_padding(self, mock_pu, graph_padding):
        from nvalchemi.models.uma import UMAWrapper

        settings = SimpleNamespace(
            base_precision_dtype=torch.float32, compile=True, merge_mole=False
        )
        mock_pu.inference_settings = settings
        mock_pu.lazy_model_intialized = False
        mock_pu.device = torch.device("cpu")
        mock_pu.move_to_device = Mock()

        def predict(data, undo_element_references=True):
            torch.compile(lambda: None, dynamic=True)
            return {
                "energy": torch.ones(data.num_graphs),
                "forces": torch.zeros(data.pos.shape[0], 3),
            }

        mock_pu.predict = Mock(side_effect=predict)
        dd_context = SimpleNamespace(
            graph_padder=object() if graph_padding else None,
            maybe_pad_graph=lambda data: data,
        )
        with (
            patch("nvalchemi.models.uma.current_dd_context", return_value=dd_context),
            patch("torch.compile", side_effect=lambda fn, **kwargs: fn) as compile_fn,
        ):
            UMAWrapper(mock_pu, task_name="omol")(_make_propane())

        assert compile_fn.call_args.kwargs["dynamic"] is (not graph_padding)


# ===========================================================================
# Distribution spec — domain-decomposition halo policy (mock-only)
# ===========================================================================


class TestGraphPartitionAdapters:
    @pytest.mark.parametrize(
        ("rank", "edge_index", "expected_scatter_target"),
        [
            (0, torch.tensor([[4, 2], [0, 1]]), torch.tensor([0, 1])),
            (1, torch.tensor([[0, 1, 3], [2, 4, 3]]), torch.tensor([0, 2, 1])),
        ],
    )
    def test_partition_maps_global_receivers_to_owned_rows(
        self, rank, edge_index, expected_scatter_target
    ):
        ctx = Mock(rank=rank, world_size=2)
        ctx.gather_meta.owner_rank = torch.tensor([0, 0, 1, 1, 1])
        original = Mock(return_value={"edge_index": edge_index})
        backbone = Mock(otf_graph=True)
        data_dict = {
            "atomic_numbers": torch.arange(5),
            "batch": torch.zeros(5, dtype=torch.long),
        }

        graph = _distributed_partition_graph.__wrapped__.__wrapped__(
            ctx, original, backbone, data_dict
        )

        assert graph["edge_index"] is edge_index
        torch.testing.assert_close(data_dict["scatter_target"], expected_scatter_target)
        assert data_dict["scatter_target"].min().item() >= 0
        assert data_dict["scatter_target"].max().item() < len(
            data_dict["atomic_numbers"]
        )
        assert "gp_node_offset" not in data_dict
        assert backbone.otf_graph is True

    def test_partition_rejects_non_owned_receiver(self):
        ctx = Mock(rank=1, world_size=2)
        ctx.gather_meta.owner_rank = torch.tensor([0, 0, 1, 1, 1])
        original = Mock(return_value={"edge_index": torch.tensor([[0, 3], [1, 3]])})
        backbone = Mock(otf_graph=True)
        data_dict = {
            "atomic_numbers": torch.arange(5),
            "batch": torch.zeros(5, dtype=torch.long),
        }

        with pytest.raises(RuntimeError, match="outside this rank's owned atom block"):
            _distributed_partition_graph.__wrapped__.__wrapped__(
                ctx, original, backbone, data_dict
            )

    def test_edgewise_passes_scatter_target_to_forward_chunk(self):
        edgewise = Mock()
        expected = torch.randn(2, 4)
        edgewise.forward_chunk.return_value = expected
        x = torch.randn(2, 3, 4)
        x_full = torch.randn(5, 3, 4)
        x_edge = torch.randn(3, 8)
        edge_index = torch.tensor([[4, 0, 3], [2, 4, 3]])
        wigner = torch.randn(3, 2)
        wigner_inv_envelope = torch.randn(3, 2)
        scatter_target = torch.tensor([0, 2, 1])

        with patch(
            "nvalchemi.models.uma.refresh_neighbors", return_value=x_full
        ) as refresh:
            result = _distributed_edgewise_gather.__wrapped__(
                Mock(),
                Mock(),
                edgewise,
                x,
                x_edge,
                edge_index,
                wigner,
                wigner_inv_envelope,
                5,
                scatter_target,
            )

        assert result is expected
        refresh.assert_called_once_with(x)
        edgewise.forward_chunk.assert_called_once_with(
            x_full,
            2,
            x_edge,
            edge_index,
            wigner,
            wigner_inv_envelope,
            scatter_target,
        )

    def test_edgewise_requires_scatter_target(self):
        with pytest.raises(RuntimeError, match="did not provide scatter_target"):
            _distributed_edgewise_gather.__wrapped__(
                Mock(),
                Mock(),
                Mock(),
                torch.randn(2, 3, 4),
                torch.randn(3, 8),
                torch.tensor([[4, 0, 3], [2, 4, 3]]),
                torch.randn(3, 2),
                torch.randn(3, 2),
                5,
            )


class TestMLIPSpec:
    def test_inherits_uma_storage_modes(self, mock_omol):
        """Spec carries the halo storage policy (default modes).

        The per-block edge→node aggregation is owned-complete under the halo
        (ghost-shell) policy, so the correction is a per-block input refresh +
        boundary fold ``MethodAdapter``\\s on the fairchem backbone (see
        :meth:`test_registers_boundary_fold_adapters`), NOT a ``scatter_mode``
        override — so the policy keeps the preset's default ``halo_read`` gather
        mode. (The old ``scatter="local"`` override and the ``ScatterOutputs``
        Triton ``custom_ops`` both belonged to the retired ``gp_utils``/
        replicated design.)
        """
        from nvalchemi.distributed._core.storage_policy import HaloStoragePolicy

        spec = mock_omol.distribution_spec()
        policy = spec.distribution.policy
        assert isinstance(policy, HaloStoragePolicy)
        assert policy.gather_mode == "halo_read"
        assert spec.system_reductions is True

    def test_no_triton_custom_ops(self, mock_omol):
        """No ``custom_ops``: the retired ``gp_utils``/replicated design
        registered five ``torch.ops.fairchem._kernel_*`` OpAdapters (two carrying
        ``ScatterOutputs``); the current halo design corrects at the fairchem
        module boundary via fold adapters instead, so ``custom_ops`` is empty."""
        spec = mock_omol.distribution_spec()
        assert spec.distribution.custom_ops == ()

    def test_registers_boundary_fold_adapters(self, mock_omol):
        """The per-block edge→node correction and the owned-only + all-reduce
        energy/element-reference reduction are carried by method/function fold
        adapters on the fairchem backbone (lowered onto ``third_party_helpers``),
        which replaced the retired ``ScatterOutputs`` Triton OpAdapters.

        Under the refresh-only halo policy the edge→node folds reduce to a pure
        input refresh (owned-complete); under graph-parallel the same adapters
        become an all-reduce — the point here is only that they are declared.
        """
        spec = mock_omol.distribution_spec()
        helpers = spec.distribution.third_party_helpers
        methods = {
            (h.class_name, h.method_name) for h in helpers if hasattr(h, "method_name")
        }
        funcs = {
            (h.module_path.split(".")[-1], h.attr_name)
            for h in helpers
            if hasattr(h, "attr_name")
        }
        # Per-block input refresh + the two edge→node aggregation recombines that
        # replaced the ScatterOutputs OpAdapters.
        assert ("eSCNMD_Block", "forward") in methods
        assert ("Edgewise", "forward") in methods
        assert ("EdgeDegreeEmbedding", "forward") in methods
        # Owned-only + all_reduce per-system energy reduction, patched on both
        # module bindings of ``reduce_node_to_system``.
        assert ("outputs", "reduce_node_to_system") in funcs
        assert ("escn_md", "reduce_node_to_system") in funcs
        # Element-reference undo summed over owned atoms only.
        assert ("ElementReferences", "undo_refs") in methods
        # MoLE composition-consistency guard (version-selected between the
        # fairchem<=2.19 and >=2.21 method names).
        assert ("eSCNMDBackbone", "_get_composition_info") in methods or (
            "eSCNMDMoeBackbone",
            "_get_merged_mole_consistency_info",
        ) in methods

    def test_graph_partition_registers_partition_adapters(self, mock_omol):
        from nvalchemi.distributed.config import StrategyKind

        spec = mock_omol.distribution_spec(StrategyKind.GRAPH_PARTITION)
        helpers = spec.distribution.third_party_helpers
        replacements = {
            (helper.class_name, helper.method_name): helper.replacement
            for helper in helpers
            if hasattr(helper, "method_name")
        }

        assert replacements[("eSCNMDBackbone", "_generate_graph")] is (
            _distributed_partition_graph
        )
        assert replacements[("Edgewise", "forward")] is _distributed_edgewise_gather


# ===========================================================================
# Checkpoint tests — real fairchem checkpoint (skipped without HF access)
# ===========================================================================


@pytest.fixture(scope="module")
def predict_unit():
    """Load the UMA predict unit once for the module.

    Skips the dependent tests if HF access or download fails.
    """
    from fairchem.core.calculate import pretrained_mlip
    from huggingface_hub.errors import GatedRepoError

    try:
        return pretrained_mlip.get_predict_unit(_CKPT, device=_DEVICE)
    except GatedRepoError as e:
        pytest.skip(f"no HF access to UMA checkpoint {_CKPT}: {e}")
    except Exception as e:  # noqa: BLE001 — top-level guard for CI portability
        pytest.skip(f"could not load UMA checkpoint {_CKPT}: {e}")


@pytest.fixture(scope="module")
def wrapper_omol() -> UMAWrapper:
    """Load an OMol wrapper through its checkpoint factory in eager batch mode."""
    from huggingface_hub.errors import (
        EntryNotFoundError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
    )

    try:
        return UMAWrapper.from_checkpoint(
            _CKPT,
            task_name="omol",
            device=_DEVICE,
            inference_settings="batch",
        )
    except (
        HfHubHTTPError,
        EntryNotFoundError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
    ) as e:
        pytest.skip(f"no access to UMA checkpoint {_CKPT}: {e}")


@pytest.fixture(scope="module")
def calc_omol(wrapper_omol):
    from fairchem.core.calculate.ase_calculator import FAIRChemCalculator

    return FAIRChemCalculator(
        predict_unit=wrapper_omol.predict_unit,
        task_name="omol",
    )


@pytest.fixture(scope="module")
def calc_omat(predict_unit):
    from fairchem.core.calculate.ase_calculator import FAIRChemCalculator

    return FAIRChemCalculator(predict_unit=predict_unit, task_name="omat")


@pytest.fixture(scope="module")
def wrapper_omat(predict_unit) -> UMAWrapper:
    return UMAWrapper(predict_unit, task_name="omat")


def _propane_atoms() -> Atoms:
    """Propane C3H8 — OMol test system."""
    positions = np.array(
        [
            [0.0000, 0.0000, 0.0000],
            [1.5260, 0.0000, 0.0000],
            [2.0330, 1.4360, 0.0000],
            [-0.5093, 1.0222, 0.0000],
            [-0.5093, -0.5111, 0.8853],
            [-0.5093, -0.5111, -0.8853],
            [2.0319, -0.5111, 0.8853],
            [2.0319, -0.5111, -0.8853],
            [3.1193, 1.4360, 0.0000],
            [1.6763, 1.9471, 0.8853],
            [1.6763, 1.9471, -0.8853],
        ]
    )
    numbers = [6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1]
    atoms = Atoms(numbers=numbers, positions=positions, pbc=False)
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    return atoms


def _bcc_fe_atoms() -> Atoms:
    """bcc Fe, 2x2x2 supercell — OMat test system (16 atoms)."""
    return bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2)


def _atomicdata_from_ase(atoms: Atoms) -> AtomicData:
    """Convert an ASE ``Atoms`` into our ``AtomicData`` (CPU tensors)."""
    pos = torch.as_tensor(np.asarray(atoms.positions), dtype=torch.float32)
    numbers = torch.as_tensor(np.asarray(atoms.get_atomic_numbers()), dtype=torch.long)
    fields = {"positions": pos, "atomic_numbers": numbers}
    if atoms.get_pbc().any():
        fields["cell"] = torch.as_tensor(
            np.asarray(atoms.cell.array), dtype=torch.float32
        ).unsqueeze(0)
        fields["pbc"] = torch.as_tensor(
            np.asarray(atoms.pbc), dtype=torch.bool
        ).reshape(1, 3)
    return AtomicData(**fields)


def _bcc_fe_batch(device: str | torch.device, seed: int = 42) -> Batch:
    """bcc Fe 2x2x2 (16 atoms) on *device* with MB velocities at 300 K.

    Carries positions / atomic_numbers / atomic_masses / cell / pbc /
    velocities — ready for NVE and for the GPU-resident turbo forward.
    """
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2)
    n = len(atoms)
    positions = torch.as_tensor(
        np.asarray(atoms.positions), dtype=torch.float32, device=device
    )
    numbers = torch.as_tensor(
        np.asarray(atoms.get_atomic_numbers()), dtype=torch.long, device=device
    )
    masses = torch.full((n,), 55.845, dtype=torch.float32, device=device)
    cell = torch.as_tensor(
        np.asarray(atoms.cell.array), dtype=torch.float32, device=device
    ).unsqueeze(0)
    pbc = torch.ones(1, 3, dtype=torch.bool, device=device)

    kB = 8.617333262e-5  # eV/K
    g = torch.Generator(device="cpu").manual_seed(seed)
    vel = torch.randn(n, 3, generator=g).to(device) * float(
        (kB * 300.0 / 55.845) ** 0.5
    )
    vel -= vel.mean(dim=0)  # zero net momentum

    data = AtomicData(
        positions=positions,
        atomic_numbers=numbers,
        atomic_masses=masses,
        cell=cell,
        pbc=pbc,
        velocities=vel,
        forces=torch.zeros_like(positions),
        energy=torch.zeros(1, 1, device=device, dtype=torch.float32),
    )
    return Batch.from_data_list([data])


# ---------------------------------------------------------------------------
# Forward equivalence vs FAIRChemCalculator
# ---------------------------------------------------------------------------


class TestOMolEquivalence:
    """OMol energy/forces and periodic stress match ``FAIRChemCalculator``."""

    @pytest.fixture(autouse=True)
    def _setup(self, wrapper_omol, calc_omol):
        self.wrapper = wrapper_omol
        self.calc = calc_omol
        self.atoms = _propane_atoms()

    def _reference(self) -> dict[str, np.ndarray]:
        atoms = self.atoms.copy()
        atoms.info = dict(self.atoms.info)
        atoms.calc = self.calc
        return {
            "energy": atoms.get_potential_energy(),
            "forces": atoms.get_forces(),
        }

    def _wrapper_result(self) -> dict[str, np.ndarray]:
        data = _atomicdata_from_ase(self.atoms)
        assert data.cell is None
        assert data.pbc is None
        batch = Batch.from_data_list([data])
        batch.charge = torch.tensor([0], dtype=torch.long)
        batch.spin = torch.tensor([1], dtype=torch.long)
        out = self.wrapper(batch)
        assert "stress" not in out
        energy = float(out["energy"].detach().cpu().numpy().flatten()[0])
        forces = out["forces"].detach().cpu().numpy()
        assert np.isfinite(energy)
        assert np.isfinite(forces).all()
        return {"energy": energy, "forces": forces}

    def test_energy_matches(self):
        ref = self._reference()
        ours = self._wrapper_result()
        # fp32 precision — 1e-4 eV absolute covers round-trip jitter.
        assert np.isclose(ours["energy"], ref["energy"], atol=1e-4, rtol=1e-5), (
            f"energy mismatch: ours={ours['energy']:.6f} "
            f"ref={ref['energy']:.6f} diff={ours['energy'] - ref['energy']:.2e}"
        )

    def test_forces_match(self):
        ref = self._reference()
        ours = self._wrapper_result()
        assert ours["forces"].shape == ref["forces"].shape
        np.testing.assert_allclose(ours["forces"], ref["forces"], atol=1e-4, rtol=1e-4)

    def test_periodic_energy_forces_stress_match(self):
        atoms = self.atoms.copy()
        atoms.set_cell([8.0, 8.0, 8.0])
        atoms.center()
        atoms.pbc = True

        atoms.calc = self.calc
        ref = {
            "energy": atoms.get_potential_energy(),
            "forces": atoms.get_forces(),
            "stress": atoms.get_stress(voigt=False),
        }

        data = _atomicdata_from_ase(atoms)
        assert data.cell is not None
        data.pbc = None  # Exercise OMol's cell-present, PBC-omitted default.
        batch = Batch.from_data_list([data])
        assert batch.cell is not None
        assert not hasattr(batch, "pbc")
        batch.charge = torch.tensor([0], dtype=torch.long)
        batch.spin = torch.tensor([1], dtype=torch.long)
        ours = self.wrapper(batch)

        assert np.isfinite(ref["energy"])
        assert np.isfinite(ref["forces"]).all()
        assert np.isfinite(ref["stress"]).all()
        energy = float(ours["energy"].detach().cpu().numpy().flatten()[0])
        forces = ours["forces"].detach().cpu().numpy()
        stress = ours["stress"]
        assert np.isfinite(energy)
        assert np.isfinite(forces).all()
        assert stress.shape == (1, 3, 3)
        assert (
            stress.dtype
            == self.wrapper.predict_unit.inference_settings.base_precision_dtype
        )
        assert torch.isfinite(stress).all()
        assert np.isclose(energy, ref["energy"], atol=1e-4, rtol=1e-5), (
            f"energy mismatch: ours={energy:.6f} "
            f"ref={ref['energy']:.6f} diff={energy - ref['energy']:.2e}"
        )
        np.testing.assert_allclose(forces, ref["forces"], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(
            stress[0].detach().cpu().numpy(),
            ref["stress"],
            atol=1e-4,
            rtol=1e-4,
        )


class TestOMatEquivalence:
    """bcc Fe 2x2x2 energy/forces/stress match ``FAIRChemCalculator``."""

    @pytest.fixture(autouse=True)
    def _setup(self, wrapper_omat, calc_omat):
        self.wrapper = wrapper_omat
        self.calc = calc_omat
        self.atoms = _bcc_fe_atoms()

    def _reference(self) -> dict[str, np.ndarray]:
        atoms = self.atoms.copy()
        atoms.calc = self.calc
        return {
            "energy": atoms.get_potential_energy(),
            "forces": atoms.get_forces(),
            "stress": atoms.get_stress(voigt=False),
        }

    def _wrapper_result(self) -> dict[str, np.ndarray]:
        data = _atomicdata_from_ase(self.atoms)
        batch = Batch.from_data_list([data])
        out = self.wrapper(batch)
        return {
            "energy": float(out["energy"].detach().cpu().numpy().flatten()[0]),
            "forces": out["forces"].detach().cpu().numpy(),
            "stress": out["stress"].detach().cpu().numpy()[0],
        }

    def test_energy_matches(self):
        ref = self._reference()
        ours = self._wrapper_result()
        assert np.isclose(ours["energy"], ref["energy"], atol=1e-4, rtol=1e-5), (
            f"energy mismatch: ours={ours['energy']:.6f} "
            f"ref={ref['energy']:.6f} diff={ours['energy'] - ref['energy']:.2e}"
        )

    def test_forces_match(self):
        ref = self._reference()
        ours = self._wrapper_result()
        np.testing.assert_allclose(ours["forces"], ref["forces"], atol=1e-4, rtol=1e-4)

    def test_stress_matches(self):
        ref = self._reference()
        ours = self._wrapper_result()
        # Reference is (3, 3); ours is (3, 3) after the adapt_output path.
        np.testing.assert_allclose(
            ours["stress"].reshape(3, 3),
            ref["stress"].reshape(3, 3),
            atol=1e-4,
            rtol=1e-4,
        )


# ---------------------------------------------------------------------------
# Charged inputs — total charge must propagate into the OMol head
# ---------------------------------------------------------------------------


class TestChargedInputs:
    """OMol energies respond to (and correctly use) the total-charge input."""

    def _wrapper_energy(self, wrapper, charge: int, spin: int) -> float:
        batch = Batch.from_data_list([_atomicdata_from_ase(_propane_atoms())])
        batch.charge = torch.tensor([charge], dtype=torch.long)
        batch.spin = torch.tensor([spin], dtype=torch.long)
        return float(wrapper(batch)["energy"].detach().cpu().flatten()[0])

    def test_charge_changes_energy(self, wrapper_omol):
        """Neutral singlet vs anion doublet — charge must alter the energy."""
        e_neutral = self._wrapper_energy(wrapper_omol, charge=0, spin=1)
        e_anion = self._wrapper_energy(wrapper_omol, charge=-1, spin=2)
        assert math.isfinite(e_neutral) and math.isfinite(e_anion)
        assert abs(e_anion - e_neutral) > 1e-3, (
            f"charge had no effect: neutral={e_neutral:.6f} anion={e_anion:.6f}"
        )

    def test_charged_matches_calculator(self, wrapper_omol, calc_omol):
        """A charged wrapper run matches ``FAIRChemCalculator`` with the same
        charge/spin — confirming charge is passed through correctly, not just
        that *something* changed."""
        atoms = _propane_atoms()
        atoms.info["charge"] = -1
        atoms.info["spin"] = 2
        atoms.calc = calc_omol
        ref = atoms.get_potential_energy()
        ours = self._wrapper_energy(wrapper_omol, charge=-1, spin=2)
        assert np.isclose(ours, ref, atol=1e-4, rtol=1e-5), (
            f"charged energy mismatch: ours={ours:.6f} ref={ref:.6f}"
        )


# ---------------------------------------------------------------------------
# NVE energy conservation (slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestNVEStability:
    """NVE drift over a short trajectory must stay below 1 meV/atom."""

    def test_bcc_fe_300k(self, wrapper_omat):
        """1000-step NVE on bcc Fe 2x2x2 at 300 K — drift < 1 meV/atom."""
        from nvalchemi.dynamics.base import DynamicsStage

        n_steps = int(os.environ.get("NVALCHEMI_UMA_NVE_STEPS", 1000))
        dt_fs = float(os.environ.get("NVALCHEMI_UMA_NVE_DT_FS", 0.5))
        stride = max(1, n_steps // 10)
        threshold_ev_per_atom = 1e-3

        batch = _bcc_fe_batch(_DEVICE)
        n_atoms = batch.num_nodes
        nve = NVE(wrapper_omat, dt=dt_fs)

        trajectory: list[tuple[int, float]] = []

        def _total_energy(b: Batch) -> float:
            pe = b.energy.squeeze(-1).sum().item()
            ke = kinetic_energy_per_graph(
                b.velocities, b.atomic_masses, b.batch_idx, b.num_graphs
            )
            return pe + ke.squeeze(-1).sum().item()

        def _energy_probe(ctx, stage):
            if ctx.step_count % stride == 0 or ctx.step_count == n_steps:
                trajectory.append((ctx.step_count, _total_energy(ctx.batch)))

        _energy_probe.stage = DynamicsStage.AFTER_STEP
        _energy_probe.frequency = 1
        nve.register_hook(_energy_probe)

        nve.run(batch, n_steps=n_steps)

        assert trajectory, "no energy samples recorded"
        e0, e_final = trajectory[0][1], trajectory[-1][1]
        drift_per_atom = abs(e_final - e0) / n_atoms
        print(
            f"\nNVE stability ({_CKPT}, bcc Fe 2x2x2, 300 K, {n_steps} @ {dt_fs} fs): "
            f"drift {drift_per_atom * 1e3:.4f} meV/atom"
        )
        assert drift_per_atom < threshold_ev_per_atom, (
            f"NVE drift {drift_per_atom * 1e3:.3f} meV/atom exceeds "
            f"1 meV/atom over {n_steps} steps"
        )


# ---------------------------------------------------------------------------
# Turbo / torch.compile device path (slow, CUDA only)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="turbo/compile device-placement path is CUDA-specific",
)
class TestTurboCompile:
    """UMA under ``inference_settings="turbo"`` (compile + MoLE merge).

    Reproduces the original failing scenario — a GPU-resident first
    forward under turbo, which used to crash with a CPU/CUDA device
    mismatch (fairchem's lazy MoLE merge ran before its normal device move).
    ``UMAWrapper.forward`` moves the model and first input to CUDA before
    Fairchem performs the merge.
    """

    @pytest.fixture(scope="class")
    def wrapper_turbo(self) -> UMAWrapper:
        from huggingface_hub.errors import GatedRepoError

        try:
            return UMAWrapper.from_checkpoint(
                _CKPT, task_name="omat", device="cuda", inference_settings="turbo"
            )
        except GatedRepoError as e:
            pytest.skip(f"no HF access to UMA checkpoint {_CKPT}: {e}")
        except Exception as e:  # noqa: BLE001 — top-level guard for CI portability
            pytest.skip(f"could not load UMA checkpoint {_CKPT}: {e}")

    def test_gpu_resident_first_forward(self, wrapper_turbo: UMAWrapper) -> None:
        """A GPU-resident first forward (lazy merge + compile) must run and
        return finite, on-device outputs — the case that used to crash."""
        out = wrapper_turbo(_bcc_fe_batch("cuda"))
        assert out["energy"].shape == (1, 1)
        assert out["forces"].shape == (16, 3)
        assert out["stress"].shape == (1, 3, 3)
        assert torch.isfinite(out["energy"]).all()
        assert torch.isfinite(out["forces"]).all()
        assert out["forces"].device.type == "cuda"

    def test_second_forward_after_init(self, wrapper_turbo: UMAWrapper) -> None:
        """After lazy init, a fresh GPU batch still runs on-device."""
        out = wrapper_turbo(_bcc_fe_batch("cuda"))
        assert torch.isfinite(out["energy"]).all()
        assert out["forces"].device.type == "cuda"
