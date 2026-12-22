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
"""
Tests for BaseDynamics per-system _state batch lifecycle:
  - Lazy initialization via _ensure_state_initialized
  - Correct tensor shapes for every integrator
  - State cardinality matches graphs or group-aware update units
  - State sync after inflight batch refills (refill_check)
  - FusedStage sub-stage initialization via masked_update
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import Mock, patch

import pytest
import torch

from nvalchemi.data import Batch
from nvalchemi.dynamics.base import BaseDynamics, DynamicsStage

from .conftest import _make_atomic_data, _make_batch, _make_model, _MockSampler

# FIRE is deprecated in favour of FIRE2; these tests still exercise it.
pytestmark = pytest.mark.filterwarnings(
    "ignore:FIRE(VariableCell)? is deprecated:DeprecationWarning"
)


class _TestState:
    """Minimal iterable state container matching BaseDynamics' state contract."""

    def __init__(self, value: torch.Tensor) -> None:
        self.value = value

    @property
    def num_graphs(self) -> int:
        """Return the number of state rows."""
        return self.value.shape[0]

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Iterate over named state tensors."""
        return iter((("value", self.value),))


class _StatefulDynamics(BaseDynamics):
    """Minimal dynamics implementation for generic state-management tests."""

    __provides_keys__: set[str] = {"positions"}

    def _init_state(self, batch: Batch) -> None:
        self._state = _TestState(
            torch.zeros(
                self._num_update_units(batch),
                dtype=batch.positions.dtype,
                device=batch.device,
            )
        )

    def pre_update(self, batch: Batch) -> None:
        """Increment positions and every update unit's state."""
        batch.positions.add_(1.0)
        self._state.value.add_(1.0)

    def post_update(self, batch: Batch) -> None:
        """No-op after the model evaluation."""


def _discover_dynamics_implementations() -> list[type]:
    """Return all dynamics classes from integrator and optimizer modules."""
    from importlib import import_module
    from inspect import getmembers, isabstract, isclass
    from pkgutil import walk_packages

    from nvalchemi.dynamics import integrators, optimizers
    from nvalchemi.dynamics.base import BaseDynamics

    discovered = []
    for package in (integrators, optimizers):
        for module_info in walk_packages(
            package.__path__, prefix=f"{package.__name__}."
        ):
            module = import_module(module_info.name)
            discovered.extend(
                cls
                for _, cls in getmembers(module, isclass)
                if cls.__module__ == module.__name__
                and issubclass(cls, BaseDynamics)
                and not isabstract(cls)
            )
    return sorted(discovered, key=lambda cls: f"{cls.__module__}.{cls.__name__}")


_STATE_INIT_ARGUMENTS = {
    "dt": 0.1,
    "temperature": 300.0,
    "friction": 0.1,
    "pressure": 0.0,
    "barostat_time": 1.0,
    "thermostat_time": 1.0,
}

# ---------------------------------------------------------------------------
# TestStateLazyInit
# ---------------------------------------------------------------------------


class TestStateLazyInit:
    """Calling step() without manually calling _init_state should succeed."""

    def _run_step(self, dynamics, batch):
        dynamics.step(batch)

    @pytest.mark.parametrize(
        "dynamics_cls",
        [
            cls
            for cls in _discover_dynamics_implementations()
            if cls.__name__
            in {
                "NVE",
                "NVTLangevin",
                "NVTNoseHoover",
                "NPT",
                "NPH",
                "FIRE",
                "FIREVariableCell",
                "FIRE2VariableCell",
                "LBFGSVariableCell",
            }
        ],
        ids=lambda cls: cls.__name__,
    )
    @pytest.mark.parametrize("by_group", [False, True])
    def test_graph_state_dynamics_reject_grouped_mode(self, dynamics_cls, by_group):
        """Reject grouped mode at construction, before any state can be created."""
        from inspect import signature

        kwargs = {
            name: value
            for name, value in _STATE_INIT_ARGUMENTS.items()
            if name in signature(dynamics_cls).parameters
        }
        model = _make_model(needs_stress="stress" in dynamics_cls.__needs_keys__)
        if by_group:
            with pytest.raises(
                NotImplementedError,
                match=f"{dynamics_cls.__name__} does not support by_group=True",
            ):
                dynamics_cls(model=model, by_group=True, **kwargs)
        else:
            dyn = dynamics_cls(model=model, by_group=False, **kwargs)
            assert not dyn.by_group

    def test_nve_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.integrators.nve import NVE

        model = _make_model()
        batch = _make_batch(2)
        nve = NVE(model=model, dt=0.1)
        assert not hasattr(nve, "_state")
        self._run_step(nve, batch)
        assert hasattr(nve, "_state")

    def test_nvt_langevin_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin

        model = _make_model()
        batch = _make_batch(2)
        dyn = NVTLangevin(model=model, dt=0.1, temperature=300.0, friction=0.1)
        assert not hasattr(dyn, "_state")
        self._run_step(dyn, batch)
        assert hasattr(dyn, "_state")

    def test_nvt_nhc_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.integrators.nvt_nose_hoover import NVTNoseHoover

        model = _make_model()
        batch = _make_batch(2)
        dyn = NVTNoseHoover(model=model, dt=0.1, temperature=300.0, thermostat_time=1.0)
        assert not hasattr(dyn, "_state")
        self._run_step(dyn, batch)
        assert hasattr(dyn, "_state")

    def test_fire_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        batch = _make_batch(2)
        dyn = FIRE(model=model, dt=0.1)
        assert not hasattr(dyn, "_state")
        self._run_step(dyn, batch)
        assert hasattr(dyn, "_state")

    def test_fire2_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.optimizers.fire2 import FIRE2

        model = _make_model()
        batch = _make_batch(2)
        dyn = FIRE2(model=model, dt=0.05)
        assert not hasattr(dyn, "_state")
        self._run_step(dyn, batch)
        assert hasattr(dyn, "_state")

    def test_lbfgs_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.optimizers.lbfgs import LBFGS

        model = _make_model()
        batch = _make_batch(2)
        dyn = LBFGS(model=model)
        assert not hasattr(dyn, "_state")
        self._run_step(dyn, batch)
        assert hasattr(dyn, "_state")

    def test_npt_state_initialized_on_first_step(self):
        # NPT/NPH step() exercises warp kernels that require a GPU or a
        # specific dtype configuration not available in the CPU test env.
        # Validate lazy-init via _ensure_state_initialized directly, which
        # covers the same code path as the top of step().
        from nvalchemi.dynamics.integrators.npt import NPT

        model = _make_model(needs_stress=True)
        batch = _make_batch(2, with_cell=True)
        dyn = NPT(
            model=model,
            dt=0.1,
            temperature=300.0,
            pressure=0.0,
            barostat_time=1.0,
            thermostat_time=1.0,
        )
        assert not hasattr(dyn, "_state")
        dyn._ensure_state_initialized(batch)
        assert hasattr(dyn, "_state")

    def test_nph_state_initialized_on_first_step(self):
        from nvalchemi.dynamics.integrators.nph import NPH

        model = _make_model(needs_stress=True)
        batch = _make_batch(2, with_cell=True)
        dyn = NPH(model=model, dt=0.1, pressure=0.0, barostat_time=1.0)
        assert not hasattr(dyn, "_state")
        dyn._ensure_state_initialized(batch)
        assert hasattr(dyn, "_state")

    def test_demo_dynamics_no_state(self):
        from nvalchemi.dynamics.demo import DemoDynamics

        model = _make_model()
        batch = _make_batch(2)
        dyn = DemoDynamics(model=model, n_steps=1, dt=0.5)
        self._run_step(dyn, batch)
        # DemoDynamics has no _init_state override → _state should not be set
        assert not hasattr(dyn, "_state")

    def test_second_step_does_not_reinitialize(self):
        """_ensure_state_initialized must not overwrite _state on subsequent steps."""
        from nvalchemi.dynamics.integrators.nve import NVE

        model = _make_model()
        batch = _make_batch(1)
        nve = NVE(model=model, dt=0.1)
        nve.step(batch)
        state_id = id(nve._state)
        nve.step(batch)
        # _state object should be the same (not reallocated)
        assert id(nve._state) == state_id


# ---------------------------------------------------------------------------
# TestStateShapes
# ---------------------------------------------------------------------------


class TestStateShapes:
    """Verify _state tensor shapes for each integrator."""

    @pytest.mark.parametrize("M", [1, 3])
    def test_nve_shapes(self, M):
        from nvalchemi.dynamics.integrators.nve import NVE

        model = _make_model()
        batch = _make_batch(M)
        dyn = NVE(model=model, dt=0.1)
        dyn._init_state(batch)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize(
        "dynamics_cls",
        _discover_dynamics_implementations(),
        ids=lambda cls: cls.__name__,
    )
    def test_all_state_fields_are_entity_major(self, dynamics_cls):
        """Require every state tensor to lead with its owning entity.

        BaseDynamics._save_state_fields clones every state field, and
        index_select/append gather along dimension zero, so each field must
        have shape [level cardinality, *trailing]: num_graphs for the system
        level, the summed segment lengths for a segmented level.

        Implementations are discovered automatically so a newly added
        integrator or optimizer cannot be silently omitted. A new required
        constructor argument must be given a representative value in
        _STATE_INIT_ARGUMENTS before this test can instantiate the class.
        """
        from inspect import Parameter, signature

        needs_stress = "stress" in dynamics_cls.__needs_keys__
        model = _make_model(needs_stress=needs_stress)
        constructor_args = {"model": model}
        missing_args = []
        for name, parameter in signature(dynamics_cls).parameters.items():
            if name == "model":
                continue
            if name in _STATE_INIT_ARGUMENTS:
                constructor_args[name] = _STATE_INIT_ARGUMENTS[name]
            elif parameter.default is Parameter.empty and parameter.kind not in {
                Parameter.VAR_POSITIONAL,
                Parameter.VAR_KEYWORD,
            }:
                missing_args.append(name)

        assert not missing_args, (
            f"{dynamics_cls.__name__} has required constructor arguments without "
            f"representative test values: {missing_args}. Add them to "
            "_STATE_INIT_ARGUMENTS."
        )

        num_graphs = 3
        needs_cell = needs_stress or "cell" in dynamics_cls.__provides_keys__
        batch = _make_batch(num_graphs, with_cell=needs_cell)
        dynamics = dynamics_cls(**constructor_args)
        dynamics._ensure_state_initialized(batch)

        state = getattr(dynamics, "_state", None)
        if state is None:
            assert dynamics._save_state_fields() == {}
            return

        from nvalchemi.data.level_storage import SegmentedLevelStorage

        saved = dynamics._save_state_fields()
        assert state.num_graphs == num_graphs
        assert saved.keys() == {key for key, _ in state}

        # Expected leading dimension per level: graphs for a uniform level,
        # total elements for a segmented one.
        expected_leading = {}
        for group in state._storage.groups.values():
            leading = (
                int(group.segment_lengths.sum())
                if isinstance(group, SegmentedLevelStorage)
                else num_graphs
            )
            for key in group.keys():
                expected_leading[key] = leading

        for key, value in state:
            assert isinstance(value, torch.Tensor), key
            assert value.ndim > 0, key
            assert value.shape[0] == expected_leading[key], key
            assert saved[key].shape == value.shape, key
            assert saved[key].data_ptr() != value.data_ptr(), key

    @pytest.mark.parametrize("M", [1, 3])
    def test_nvt_langevin_shapes(self, M):
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin

        model = _make_model()
        batch = _make_batch(M)
        dyn = NVTLangevin(model=model, dt=0.1, temperature=300.0, friction=0.1)
        dyn._init_state(batch)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.temperature.shape == (M,)
        assert dyn._state.friction.shape == (M,)
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M,C", [(1, 3), (3, 5)])
    def test_nvt_nhc_shapes(self, M, C):
        from nvalchemi.dynamics.integrators.nvt_nose_hoover import NVTNoseHoover

        model = _make_model()
        batch = _make_batch(M)
        dyn = NVTNoseHoover(
            model=model, dt=0.1, temperature=300.0, thermostat_time=1.0, chain_length=C
        )
        dyn._init_state(batch)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.temperature.shape == (M,)
        assert dyn._state.nhc_eta.shape == (M, C)
        assert dyn._state.nhc_eta_dot.shape == (M, C)
        assert dyn._state.nhc_Q.shape == (M, C)
        assert dyn._state.nhc_ndof.shape == (M,)
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 2])
    def test_npt_shapes(self, M):
        from nvalchemi.dynamics.integrators.npt import NPT

        model = _make_model()
        batch = _make_batch(M, with_cell=True)
        C = 3
        dyn = NPT(
            model=model,
            dt=0.1,
            temperature=300.0,
            pressure=0.0,
            barostat_time=1.0,
            thermostat_time=1.0,
            chain_length=C,
        )
        dyn._init_state(batch)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.nhc_eta.shape == (M, C)
        assert dyn._state.nhc_b_eta.shape == (M, C)
        assert dyn._state.cell_velocity.shape == (M, 3, 3)
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 2])
    def test_nph_shapes(self, M):
        from nvalchemi.dynamics.integrators.nph import NPH

        model = _make_model()
        batch = _make_batch(M, with_cell=True)
        dyn = NPH(model=model, dt=0.1, pressure=0.0, barostat_time=1.0)
        dyn._init_state(batch)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.W.shape == (M,)
        assert dyn._state.cell_velocity.shape == (M, 3, 3)
        assert dyn._state.pressure_tensors.shape == (M, 9)
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 3])
    def test_fire_shapes(self, M):
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        batch = _make_batch(M)
        dyn = FIRE(model=model, dt=0.1)
        dyn._init_state(batch)
        for key in [
            "dt",
            "alpha",
            "alpha_start",
            "f_alpha",
            "maxstep",
            "f_dec",
            "f_inc",
            "dt_max",
            "dt_min",
        ]:
            assert getattr(dyn._state, key).shape == (M,), key
        for key in ["n_min", "uphill_flag", "n_steps_positive"]:
            val = getattr(dyn._state, key)
            assert val.shape == (M,), key
            assert val.dtype == torch.int32, key
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 3])
    def test_fire_variable_cell_shapes(self, M):
        from nvalchemi.dynamics.optimizers.fire import FIREVariableCell

        model = _make_model()
        batch = _make_batch(M, with_cell=True)
        dyn = FIREVariableCell(model=model, dt=0.1)
        dyn._init_state(batch)
        assert dyn._state.cell_velocity.shape == (M, 3, 3)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.num_graphs == M

    def test_fire_variable_cell_keeps_the_bound_warp_stream(self, gpu_device):
        """The shared Verlet kick must not re-register an already bound stream."""
        import warp as wp

        from nvalchemi.dynamics.optimizers.fire import FIREVariableCell

        batch = _make_batch(1, with_cell=True).to(gpu_device)
        model = _make_model(needs_stress=True).to(gpu_device)
        dyn = FIREVariableCell(model=model, dt=0.1, device_type=gpu_device)
        with dyn:
            assert dyn.torch_stream.cuda_stream != 0
            with patch.object(
                wp, "stream_from_torch", wraps=wp.stream_from_torch
            ) as wrap:
                dyn.step(batch)
            wrap.assert_not_called()
            dyn.torch_stream.synchronize()

    @pytest.mark.parametrize("M", [1, 3])
    def test_fire2_shapes(self, M):
        from nvalchemi.dynamics.optimizers.fire2 import FIRE2

        model = _make_model()
        batch = _make_batch(M)
        dyn = FIRE2(model=model, dt=0.05)
        dyn._init_state(batch)
        assert dyn._state.dt.shape == (M,)
        assert dyn._state.alpha.shape == (M,)
        assert dyn._state.nsteps_inc.shape == (M,)
        assert dyn._state.nsteps_inc.dtype == torch.int32
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 2])
    def test_fire2_variable_cell_shapes(self, M):
        from nvalchemi.dynamics.optimizers.fire2 import FIRE2VariableCell

        model = _make_model()
        batch = _make_batch(M, with_cell=True)
        dyn = FIRE2VariableCell(model=model, dt=0.05)
        dyn._init_state(batch)
        assert dyn._state.cell_velocities.shape == (M, 3, 3)
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 3])
    def test_lbfgs_shapes(self, M):
        from nvalchemi.dynamics.optimizers.lbfgs import LBFGS

        batch = _make_batch(M)
        dyn = LBFGS(model=_make_model(), history_size=4)
        dyn._init_state(batch)
        assert dyn._state.s_history.shape == (batch.num_nodes, 4, 3)
        assert dyn._state.ys.shape == (M, 4)
        assert dyn._state.iteration.dtype == torch.int32
        assert dyn._state.num_graphs == M

    @pytest.mark.parametrize("M", [1, 2])
    def test_lbfgs_variable_cell_shapes(self, M):
        from nvalchemi.dynamics.optimizers.lbfgs import LBFGSVariableCell

        batch = _make_batch(M, with_cell=True)
        dyn = LBFGSVariableCell(model=_make_model())
        dyn._init_state(batch)
        assert dyn._state.ref_cell.shape == (M, 3, 3)
        assert dyn._state.x_base.shape == (batch.num_nodes + 2 * M, 3)
        assert dyn._state.num_graphs == M

    def test_nve_state_dtype_matches_positions(self):
        from nvalchemi.dynamics.integrators.nve import NVE

        model = _make_model()
        batch = _make_batch(1)
        dyn = NVE(model=model, dt=0.1)
        dyn._init_state(batch)
        # State dtype must match the actual positions dtype of the batch.
        assert dyn._state.dt.dtype == batch.positions.dtype


class TestGroupedState:
    """BaseDynamics manages state by graph group when requested."""

    def _grouped_batch(self) -> Batch:
        batch = _make_batch(4, n_atoms_each=2)
        batch.set_group_layout(torch.tensor([0, 0, 1, 1]))
        return batch

    def test_grouped_state_and_update_index(self):
        batch = self._grouped_batch()
        original_batch_idx = batch.batch_idx.clone()
        dyn = _StatefulDynamics(model=_make_model(), by_group=True)
        dyn._ensure_state_initialized(batch)

        assert dyn._state.num_graphs == 2
        assert dyn._state.value.shape == (2,)
        assert dyn._num_update_units(batch) == 2
        torch.testing.assert_close(
            dyn._update_idx(batch),
            torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32),
        )
        torch.testing.assert_close(batch.batch_idx, original_batch_idx)

    def test_masked_pre_update_preserves_inactive_group_state(self):
        batch = self._grouped_batch()
        dyn = _StatefulDynamics(model=_make_model(), by_group=True)
        dyn._ensure_state_initialized(batch)
        original_positions = batch.positions.clone()

        dyn._masked_pre_update(
            batch,
            torch.tensor([True, True, False, False]),
        )

        torch.testing.assert_close(batch.positions[:4], original_positions[:4] + 1.0)
        torch.testing.assert_close(batch.positions[4:], original_positions[4:])
        torch.testing.assert_close(dyn._state.value, torch.tensor([1.0, 0.0]))

    def test_grouped_batch_requires_layout(self):
        dyn = _StatefulDynamics(model=_make_model(), by_group=True)

        with pytest.raises(ValueError, match="no group_idx"):
            dyn._ensure_state_initialized(_make_batch(2))


# ---------------------------------------------------------------------------
# TestStateInvariant
# ---------------------------------------------------------------------------


class TestStateInvariant:
    """_state.num_graphs must always equal batch.num_graphs after step()."""

    def test_nve_invariant_multi_system(self):
        from nvalchemi.dynamics.integrators.nve import NVE

        model = _make_model()
        batch = _make_batch(3)
        dyn = NVE(model=model, dt=0.1)
        for _ in range(5):
            dyn.step(batch)
            assert dyn._state.num_graphs == batch.num_graphs

    def test_fire_invariant_heterogeneous(self):
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        data_list = [_make_atomic_data(n, seed=i) for n, i in [(3, 0), (5, 1), (4, 2)]]
        batch = Batch.from_data_list(data_list)
        dyn = FIRE(model=model, dt=0.1)
        for _ in range(3):
            dyn.step(batch)
            assert dyn._state.num_graphs == batch.num_graphs == 3


# ---------------------------------------------------------------------------
# TestPipelineStateMutation
# ---------------------------------------------------------------------------


class TestPipelineStateMutation:
    """Pipeline extraction must invalidate state tied to the old batch layout."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_receive_then_partial_removal_keeps_nvt_state_aligned(self):
        """Received systems get state before a non-contiguous graduation."""
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin

        device = torch.device("cuda")
        dyn = NVTLangevin(
            model=_make_model().to(device),
            dt=0.1,
            temperature=300.0,
            friction=0.1,
        )
        dyn.active_batch = _make_batch(2).to(device)
        dyn.step(dyn.active_batch)
        assert dyn._state.num_graphs == 2

        dyn._last_converged = torch.tensor([False, True], device=device)
        dyn._buffer_to_batch(_make_batch(2, seed=10).to(device))
        assert dyn._build_context(dyn.active_batch).converged_mask is None
        assert dyn.active_batch is not None
        assert dyn.active_batch.num_graphs == 4
        assert dyn._state.num_graphs == 4

        converged = torch.tensor([0, 3], device=device)
        dyn._remove_converged_final_stage(converged)
        assert dyn.active_batch is not None
        assert dyn.active_batch.num_graphs == 2
        assert dyn._state.num_graphs == 2

        dyn.step(dyn.active_batch)
        torch.cuda.synchronize()
        assert dyn._state.num_graphs == dyn.active_batch.num_graphs

    @pytest.mark.parametrize("final_stage", [False, True], ids=["sender", "final"])
    @pytest.mark.parametrize("fused_stage", [False, True])
    def test_partial_removal_is_safe_for_next_step(self, final_stage, fused_stage):
        """Non-contiguous graduation keeps convergence and FIRE2 state aligned."""
        from nvalchemi.dynamics.optimizers.fire2 import FIRE2

        dyn = FIRE2(model=_make_model(), dt=0.1)
        engine = dyn + BaseDynamics(model=dyn.model) if fused_stage else dyn
        engine.active_batch = _make_batch(4)
        engine.step(engine.active_batch)
        admission_hook = Mock(
            spec=["stage", "frequency"],
            stage=DynamicsStage.ON_ADMISSION,
            frequency=1,
        )
        dyn.register_hook(admission_hook)

        # Make state-row preservation observable and reproduce the example's
        # partial convergence: old graph indices 0 and 3 leave the batch.
        dyn._state.alpha.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
        converged = torch.tensor([0, 3])
        dyn._last_converged = converged
        engine._last_converged = converged

        if final_stage:
            engine._remove_converged_final_stage(converged)
        else:
            engine.send_buffer = Batch.empty(
                num_systems=engine.active_batch.num_graphs,
                num_nodes=engine.active_batch.num_nodes,
                num_edges=engine.active_batch.num_edges,
                template=engine.active_batch,
                device=engine.active_batch.device,
            )
            mask = torch.zeros(4, dtype=torch.bool)
            mask[converged] = True
            engine._batch_to_buffer(mask)

        assert engine.active_batch is not None
        assert engine.active_batch.num_graphs == 2

        engine._ensure_admission_initialized(engine.active_batch)
        dispatched = admission_hook.call_args.args[0]
        assert dispatched.converged_mask is None
        assert dispatched.previous_graph_indices.tolist() == [1, 2]

        assert dyn._last_converged is None
        assert dyn._state.num_graphs == 2
        torch.testing.assert_close(dyn._state.alpha, torch.tensor([0.2, 0.3]))

        # BEFORE_STEP builds a hook context before doing any integration.  This
        # was the exact next-iteration crash when _last_converged still held 3.
        engine.step(engine.active_batch)
        assert dyn._state.num_graphs == engine.active_batch.num_graphs

    @pytest.mark.parametrize("optimizer", ["fire2", "lbfgs"])
    def test_grouped_transfers_keep_state_per_group(self, optimizer):
        """Sends, receives, and final removal keep one state row per group."""
        from nvalchemi.dynamics.optimizers.fire2 import FIRE2
        from nvalchemi.dynamics.optimizers.lbfgs import LBFGS

        if optimizer == "fire2":
            dyn, tag = FIRE2(model=_make_model(), dt=0.1, by_group=True), "alpha"
        else:
            dyn, tag = LBFGS(model=_make_model(), by_group=True), "iteration"
        batch = _make_batch(4)
        batch.set_group_layout(torch.tensor([0, 0, 1, 1]))
        dyn.active_batch = batch
        dyn.step(batch)
        getattr(dyn._state, tag).view(-1).copy_(torch.tensor([7, 9]))

        def tags() -> list[float]:
            return getattr(dyn._state, tag).view(-1).tolist()

        # Send the first group. Only the second group's row remains.
        dyn.send_buffer = Batch.empty(
            num_systems=4,
            num_nodes=batch.num_nodes,
            num_edges=batch.num_edges,
            template=batch,
        )
        dyn._batch_to_buffer(torch.tensor([True, True, False, False]))
        assert tags() == [9]

        # A three-image group arrives with fresh state appended after it.
        arriving = _make_batch(3, seed=10)
        arriving.set_group_layout(torch.zeros(3, dtype=torch.long))
        dyn._buffer_to_batch(arriving)
        fresh = getattr(dyn._make_new_state(1, dyn.active_batch), tag).view(-1)
        assert tags() == [9, fresh.item()]
        if optimizer == "lbfgs":
            layout = dyn.active_batch.group_layout
            dofs = dyn._state._storage.groups["lbfgs_dofs"]
            torch.testing.assert_close(
                dofs.segment_lengths.long(),
                torch.bincount(layout.node_to_group, minlength=2),
            )

        # The final stage removes the resident group and keeps the arrival.
        dyn._remove_converged_final_stage(torch.tensor([0, 1]))
        assert tags() == [fresh.item()]
        dyn.step(dyn.active_batch)
        assert dyn._state.num_graphs == 1


# ---------------------------------------------------------------------------
# TestMakeNewState
# ---------------------------------------------------------------------------


class TestMakeNewState:
    """Unit tests for _make_new_state on each integrator."""

    def _template(
        self, n_systems: int = 2, n_atoms: int = 4, with_cell: bool = False
    ) -> Batch:
        return _make_batch(n_systems, n_atoms, with_cell=with_cell)

    @pytest.mark.parametrize("n_new", [1, 4])
    def test_nve_make_new_state(self, n_new):
        from nvalchemi.dynamics.integrators.nve import NVE

        template = self._template()
        dyn = NVE(model=_make_model(), dt=0.1)
        state = dyn._make_new_state(n_new, template)
        assert state is not None
        assert state.dt.shape == (n_new,)
        assert state.num_graphs == n_new

    @pytest.mark.parametrize("n_new", [1, 3])
    def test_nvt_langevin_make_new_state(self, n_new):
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin

        template = self._template()
        dyn = NVTLangevin(model=_make_model(), dt=0.1, temperature=300.0, friction=0.1)
        state = dyn._make_new_state(n_new, template)
        assert state is not None
        assert state.dt.shape == (n_new,)
        assert state.temperature.shape == (n_new,)

    @pytest.mark.parametrize("n_new", [1, 2])
    def test_nvt_nhc_make_new_state(self, n_new):
        from nvalchemi.dynamics.integrators.nvt_nose_hoover import NVTNoseHoover

        template = self._template()
        C = 3
        dyn = NVTNoseHoover(
            model=_make_model(),
            dt=0.1,
            temperature=300.0,
            thermostat_time=1.0,
            chain_length=C,
        )
        state = dyn._make_new_state(n_new, template)
        assert state is not None
        assert state.nhc_eta.shape == (n_new, C)
        assert state.num_graphs == n_new

    @pytest.mark.parametrize("n_new", [1, 2])
    def test_npt_make_new_state(self, n_new):
        from nvalchemi.dynamics.integrators.npt import NPT

        template = self._template(with_cell=True)
        dyn = NPT(
            model=_make_model(),
            dt=0.1,
            temperature=300.0,
            pressure=0.0,
            barostat_time=1.0,
            thermostat_time=1.0,
        )
        state = dyn._make_new_state(n_new, template)
        assert state is not None
        assert state.cell_velocity.shape == (n_new, 3, 3)

    @pytest.mark.parametrize("n_new", [1, 3])
    def test_fire_make_new_state(self, n_new):
        from nvalchemi.dynamics.optimizers.fire import FIRE

        template = self._template()
        dyn = FIRE(model=_make_model(), dt=0.1)
        state = dyn._make_new_state(n_new, template)
        assert state is not None
        assert state.dt.shape == (n_new,)
        assert state.n_steps_positive.shape == (n_new,)
        # Fresh state: n_steps_positive should be zero
        assert (state.n_steps_positive == 0).all()

    @pytest.mark.parametrize("n_new", [1, 2])
    def test_fire2_make_new_state(self, n_new):
        from nvalchemi.dynamics.optimizers.fire2 import FIRE2

        template = self._template()
        dyn = FIRE2(model=_make_model(), dt=0.05)
        state = dyn._make_new_state(n_new, template)
        assert state is not None
        assert state.alpha.shape == (n_new,)
        assert state.num_graphs == n_new

    @pytest.mark.parametrize("n_new", [1, 2])
    def test_lbfgs_make_new_state(self, n_new):
        from nvalchemi.dynamics.optimizers.lbfgs import LBFGS

        template = self._template()
        dyn = LBFGS(model=_make_model())
        state = dyn._make_new_state(n_new, template)
        assert state.num_graphs == n_new
        # Fresh state: never evaluated, no history.
        assert (state.iteration == -1).all()
        assert (state.history_count == 0).all()

    def test_demo_dynamics_make_new_state_returns_none(self):
        from nvalchemi.dynamics.demo import DemoDynamics

        template = self._template()
        dyn = DemoDynamics(model=_make_model(), n_steps=1)
        result = dyn._make_new_state(2, template)
        assert result is None


# ---------------------------------------------------------------------------
# TestFusedStageStateInit
# ---------------------------------------------------------------------------


class TestFusedStageStateInit:
    """FusedStage sub-stages must have _state initialized via masked_update."""

    def _make_status_batch(self, n_systems: int, n_atoms: int = 4) -> Batch:
        """Batch with status and fmax tensors; half status=0, half status=1."""
        batch = _make_batch(n_systems, n_atoms)
        status = torch.zeros(n_systems, 1, dtype=torch.long)
        for i in range(n_systems // 2):
            status[i] = 1
        batch["status"] = status
        # fmax is required by the auto-registered ConvergenceHook in FusedStage.
        batch["fmax"] = torch.full((n_systems, 1), float("inf"))
        return batch

    def test_sub_stage_state_initialized_after_fused_step(self):
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        fire = FIRE(model=model, dt=0.1)
        lang = NVTLangevin(model=model, dt=0.1, temperature=300.0, friction=0.1)

        fused = fire + lang
        batch = self._make_status_batch(4)

        assert not hasattr(fire, "_state")
        assert not hasattr(lang, "_state")

        fused.step(batch)

        assert hasattr(fire, "_state")
        assert hasattr(lang, "_state")

    def test_grouped_stage_preserves_inactive_group_state(self):
        model = _make_model()
        grouped = _StatefulDynamics(model=model, by_group=True)
        second = _StatefulDynamics(model=model, by_group=True)
        fused = grouped + second

        batch = self._make_status_batch(4, n_atoms=2)
        batch.set_group_layout(torch.tensor([0, 0, 1, 1]))
        batch.status.copy_(torch.tensor([[0], [0], [1], [1]]))
        fused.step(batch)

        torch.testing.assert_close(grouped._state.value, torch.tensor([1.0, 0.0]))

    def test_sub_stages_must_agree_on_group_mode(self):
        from nvalchemi.dynamics.demo import DemoDynamics

        model = _make_model()
        grouped = _StatefulDynamics(model=model, by_group=True)
        per_graph = DemoDynamics(model=model, n_steps=1)

        with pytest.raises(ValueError, match="must agree"):
            grouped + per_graph

    def test_sub_stage_state_shapes_match_full_batch(self):
        """Sub-stage _state.num_graphs == batch.num_graphs (not masked count)."""
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        fire = FIRE(model=model, dt=0.1)
        lang = NVTLangevin(model=model, dt=0.1, temperature=300.0, friction=0.1)

        fused = fire + lang
        M = 4
        batch = self._make_status_batch(M)
        fused.step(batch)

        assert fire._state.num_graphs == M
        assert lang._state.num_graphs == M

    def test_masked_updates_preserve_inactive_sub_stage_state(self):
        """Each sub-stage advances state only for graphs owned by that stage."""
        from nvalchemi.dynamics._ops._bridge import _make_state_batch
        from nvalchemi.dynamics.base import BaseDynamics, FusedStage

        class StatefulDynamics(BaseDynamics):
            def _init_state(self, batch: Batch) -> None:
                self._state = _make_state_batch(
                    {"counter": torch.zeros(batch.num_graphs, device=batch.device)},
                    batch.device,
                )

            def pre_update(self, batch: Batch) -> None:
                self._state.counter.add_(1)

        first = StatefulDynamics(model=_make_model())
        second = StatefulDynamics(model=_make_model())
        fused = FusedStage(sub_stages=[(0, first), (1, second)])
        batch = self._make_status_batch(2)
        batch.status.copy_(torch.tensor([[0], [1]]))

        fused.step(batch)

        assert first._state.counter.tolist() == [1.0, 0.0]
        assert second._state.counter.tolist() == [0.0, 1.0]

        saved = first._save_state_fields()
        wrong_cardinality_mask = torch.ones(3, dtype=torch.bool)
        with pytest.raises(RuntimeError, match="state=2, updates=3"):
            first._restore_unmasked_state(batch, saved, wrong_cardinality_mask)


# ---------------------------------------------------------------------------
# TestStateSyncInflight
# ---------------------------------------------------------------------------


class TestStateSyncInflight:
    """refill_check must keep _state in sync with batch composition."""

    def _make_dynamics_with_sampler(self, replacements):
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        sampler = _MockSampler(replacements)
        dyn = FIRE(model=model, dt=0.1, sampler=sampler)
        return dyn, sampler

    def _make_status_batch(self, n_systems: int, n_atoms: int = 4) -> Batch:
        """Batch with all-zero status (none graduated)."""
        batch = _make_batch(n_systems, n_atoms)
        batch["status"] = torch.zeros(n_systems, 1, dtype=torch.long)
        return batch

    def _graduate_first(self, batch: Batch) -> None:
        """Mark system 0 as graduated in-place."""
        batch.status[0] = 1

    def test_state_shrinks_when_system_graduates_no_replacement(self):
        """When a system graduates and the sampler is empty, _state loses a row."""
        dyn, sampler = self._make_dynamics_with_sampler(replacements=[])
        batch = self._make_status_batch(3)

        # Initialize state via step
        dyn.step(batch)
        assert dyn._state.num_graphs == 3

        # Graduate system 0
        self._graduate_first(batch)

        # refill_check(): 1 graduated, no replacement — 2 systems remain active.
        result = dyn.refill_check(batch, exit_status=1)

        # 2 systems still running; the batch is NOT None.
        assert result is not None
        assert result.num_graphs == 2
        # State must shrink to match the 2 remaining systems.
        assert dyn._state.num_graphs == 2
        # Run is not done — 2 systems still need to finish.
        assert dyn.done is False

    def test_state_shrinks_when_system_graduates_with_replacement(self):
        """When 1 of 3 systems graduates and 1 replacement is provided."""
        replacement = _make_atomic_data(4, seed=99)
        dyn, sampler = self._make_dynamics_with_sampler(replacements=[replacement])

        batch = self._make_status_batch(3)
        dyn.step(batch)
        assert dyn._state.num_graphs == 3

        self._graduate_first(batch)
        result = dyn.refill_check(batch, exit_status=1)

        # 2 remaining + 1 replacement = 3 systems
        assert result is not None
        assert result.num_graphs == 3
        assert dyn._state.num_graphs == 3

    def test_state_preserves_remaining_values(self):
        """After refill, the remaining systems' state is unchanged."""
        replacement = _make_atomic_data(4, seed=88)
        dyn, _ = self._make_dynamics_with_sampler(replacements=[replacement])

        batch = self._make_status_batch(3)
        dyn.step(batch)

        # Run a few more steps to evolve state (n_steps_positive changes with FIRE).
        for _ in range(5):
            dyn.step(batch)

        # Capture state for systems 1 and 2 before refill.
        alpha_before = dyn._state.alpha[1:].clone()

        self._graduate_first(batch)
        result = dyn.refill_check(batch, exit_status=1)

        assert result is not None
        # After refill: system 0 (old system 1) and system 1 (old system 2)
        # should have preserved alpha values.
        torch.testing.assert_close(dyn._state.alpha[:2], alpha_before)

    def test_new_system_gets_fresh_state(self):
        """Replacement system should have default (reset) state values."""
        replacement = _make_atomic_data(4, seed=77)
        dyn, _ = self._make_dynamics_with_sampler(replacements=[replacement])

        batch = self._make_status_batch(2)
        dyn.step(batch)

        # Run steps to evolve state away from defaults.
        for _ in range(10):
            dyn.step(batch)

        self._graduate_first(batch)
        result = dyn.refill_check(batch, exit_status=1)

        assert result is not None
        assert dyn._state.num_graphs == 2

        # New system (index 1) should have n_steps_positive reset to 0.
        assert int(dyn._state.n_steps_positive[-1]) == 0
        # And alpha reset to alpha_start.
        expected_alpha = dyn.alpha_start
        assert abs(float(dyn._state.alpha[-1]) - expected_alpha) < 1e-6

    @pytest.mark.parametrize("optimizer", ["FIRE", "FIRE2", "LBFGS"])
    def test_refill_primes_new_graph_without_updating_optimizer_state(self, optimizer):
        """Refilled graphs retain initial positions and optimizer state while priming."""
        from nvalchemi.dynamics.optimizers import FIRE, FIRE2, LBFGS

        replacement = _make_atomic_data(4, seed=66)
        optimizer_class = {"FIRE": FIRE, "FIRE2": FIRE2, "LBFGS": LBFGS}[optimizer]
        kwargs = {} if optimizer == "LBFGS" else {"dt": 0.1}
        dyn = optimizer_class(
            model=_make_model(), sampler=_MockSampler([replacement]), **kwargs
        )
        batch = self._make_status_batch(2)
        dyn.step(batch)

        self._graduate_first(batch)
        result = dyn.refill_check(batch, exit_status=1)

        assert result is not None
        assert result.reprime_pending.view(-1).tolist() == [False, True]
        assert dyn._forces_primed is True
        resident_positions = result.positions[:4].clone()
        new_positions = result.positions[4:].clone()
        new_state = dyn._state.index_select(torch.tensor([1]))
        with patch.object(dyn, "_prime_forces", wraps=dyn._prime_forces) as prime:
            dyn.step(result)
        assert prime.call_count == 0
        assert not torch.equal(result.positions[:4], resident_positions)
        torch.testing.assert_close(result.positions[4:], new_positions)
        state_after = dyn._state.index_select(torch.tensor([1]))
        for level, storage in new_state._storage.groups.items():
            for key, value in storage.items():
                torch.testing.assert_close(
                    state_after._storage.groups[level][key], value
                )
        assert not result.reprime_pending.any()
        assert torch.isfinite(result.forces).all()

    def test_full_graduation_clears_state(self):
        """When all systems graduate and no replacements, _state is deleted."""
        dyn, _ = self._make_dynamics_with_sampler(replacements=[])

        batch = self._make_status_batch(2)
        dyn.step(batch)
        assert hasattr(dyn, "_state")

        # Graduate all systems.
        batch.status[:] = 1
        dyn.refill_check(batch, exit_status=1)

        assert not hasattr(dyn, "_state")
        assert dyn.done is True


# ---------------------------------------------------------------------------
# TestFusedStageStateSyncInflight
# ---------------------------------------------------------------------------


class TestFusedStageStateSyncInflight:
    """FusedStage._sync_state_to_batch must propagate to all sub-stages.

    State is only initialized in a sub-stage when ``masked_update`` is
    called with a non-empty mask (i.e. when at least one system has that
    sub-stage's status code).  All test batches here therefore include at
    least one system at each sub-stage status so that both FIRE (status=0)
    and NVTLangevin (status=1) have their ``_state`` populated after the
    first ``fused.step()`` call.
    """

    def _make_fused_with_sampler(self, replacements):
        from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin
        from nvalchemi.dynamics.optimizers.fire import FIRE

        model = _make_model()
        fire = FIRE(model=model, dt=0.1)
        lang = NVTLangevin(model=model, dt=0.1, temperature=300.0, friction=0.1)
        fused = fire + lang
        fused.sampler = _MockSampler(replacements)
        return fused, fire, lang

    def _make_mixed_status_batch(self, n_systems: int, n_atoms: int = 4) -> Batch:
        """Batch with alternating status=0 / status=1 so both sub-stages are active."""
        batch = _make_batch(n_systems, n_atoms)
        status = torch.zeros(n_systems, 1, dtype=torch.long)
        for i in range(n_systems):
            status[i] = i % 2  # alternates 0, 1, 0, 1, ...
        batch["status"] = status
        batch["fmax"] = torch.full((n_systems, 1), float("inf"))
        return batch

    def test_sub_stages_shrink_when_system_graduates_with_replacement(self):
        """After refill, both sub-stage _state tensors match the new batch size."""
        replacement = _make_atomic_data(4, seed=77)
        fused, fire, lang = self._make_fused_with_sampler(replacements=[replacement])

        # 4 systems: status [0, 1, 0, 1] — both sub-stages see at least one system.
        M = 4
        batch = self._make_mixed_status_batch(M)
        fused.step(batch)

        assert fire._state.num_graphs == M
        assert lang._state.num_graphs == M

        resident_alpha = fire._state.alpha[1:].clone()
        resident_positive_steps = fire._state.n_steps_positive[1:].clone()

        # Graduate system 0 (status must reach fused.exit_status=2 to be ejected).
        batch.status[0] = fused.exit_status
        result = fused.refill_check(batch, exit_status=fused.exit_status)

        # 3 remaining + 1 replacement = M systems again.
        assert result is not None
        assert result.num_graphs == M
        assert fire._state.num_graphs == M
        assert lang._state.num_graphs == M

        # Refill preserves existing graphs' optimizer state and initializes the replacement.
        torch.testing.assert_close(fire._state.alpha[:-1], resident_alpha)
        torch.testing.assert_close(
            fire._state.n_steps_positive[:-1], resident_positive_steps
        )
        assert fire._state.alpha[-1].item() == pytest.approx(fire.alpha_start)
        assert fire._state.n_steps_positive[-1].item() == 0
        assert result.reprime_pending.view(-1).tolist() == [False, False, False, True]
        fused.step(result)
        assert fire._state.n_steps_positive[-1].item() == 0
        assert not result.reprime_pending.any()

    def test_sub_stages_shrink_when_system_graduates_no_replacement(self):
        """With no replacement, both sub-stage _state tensors shrink."""
        fused, fire, lang = self._make_fused_with_sampler(replacements=[])

        M = 4
        batch = self._make_mixed_status_batch(M)
        fused.step(batch)

        batch.status[0] = fused.exit_status
        result = fused.refill_check(batch, exit_status=fused.exit_status)

        assert result is not None
        assert result.num_graphs == M - 1
        assert fire._state.num_graphs == M - 1
        assert lang._state.num_graphs == M - 1

    def test_sub_stages_state_cleared_on_full_graduation(self):
        """When all systems graduate and sampler is empty, sub-stage _state is deleted."""
        fused, fire, lang = self._make_fused_with_sampler(replacements=[])

        # 2 systems: status [0, 1] — both sub-stages are active.
        batch = self._make_mixed_status_batch(2)
        fused.step(batch)

        assert hasattr(fire, "_state")
        assert hasattr(lang, "_state")

        batch.status[:] = fused.exit_status
        fused.refill_check(batch, exit_status=fused.exit_status)

        assert not hasattr(fire, "_state")
        assert not hasattr(lang, "_state")
        assert fused.done is True


class TestPresetStreamSession:
    """The session honors a pre-set ``_stream`` (the pipeline sharing convention)."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_enter_with_preset_stream_keeps_it(self):
        """No new stream is created when one is set before entry."""
        from nvalchemi.dynamics.demo import DemoDynamics

        dyn = DemoDynamics(model=_make_model().to("cuda"), n_steps=1, dt=0.5)
        shared = torch.cuda.Stream()
        dyn._stream = shared
        with dyn:
            assert dyn._stream is shared
            # current_stream() builds a fresh wrapper per call; compare handles
            assert torch.cuda.current_stream().cuda_stream == shared.cuda_stream
        assert dyn._stream is None


class TestAdmissionMappings:
    """Track each current graph's index in the batch last seen by admission hooks.

    Newly arrived graphs keep index -1 until the hooks see them, even if the
    batch changes several times before the next admission dispatch.
    """

    def test_composed_membership_and_empty_reset(self, device):
        """Retained arrivals stay new, and removal discards all provenance."""
        dynamics = _StatefulDynamics(model=_make_model())
        previous = _make_batch(4).to(device)
        dynamics._ensure_admission_initialized(previous)
        retained = torch.tensor([0, 2, 3], device=device)
        current = previous.index_select(retained)
        dynamics._record_batch_change(current, retained)
        assert dynamics._pending_graph_indices is retained
        current.append(_make_batch(1).to(device))
        dynamics._record_batch_change(
            current, torch.arange(retained.numel(), device=device)
        )
        first = dynamics._pending_graph_indices
        assert first.tolist() == [0, 2, 3, -1]
        assert first.dtype == torch.long
        assert first.device == current.device

        retained = torch.tensor([1, 3], device=device)
        final = current.index_select(retained)
        final.append(_make_batch(1).to(device))
        dynamics._record_batch_change(final, retained)
        assert dynamics._pending_graph_indices.tolist() == [2, -1, -1]
        # Pending mappings are never modified in place.
        assert first.tolist() == [0, 2, 3, -1]

        # None of the last-observed members survive.
        retained = torch.tensor([1, 2], device=device)
        arrival_only = final.index_select(retained)
        before_removal = dynamics._pending_graph_indices
        dynamics._record_batch_change(arrival_only, retained)
        assert dynamics._pending_graph_indices.tolist() == [-1, -1]
        assert before_removal.tolist() == [2, -1, -1]
        empty_indices = torch.empty(0, dtype=torch.long, device=device)
        empty = Batch.empty(
            num_systems=2,
            num_nodes=arrival_only.num_nodes,
            num_edges=0,
            template=arrival_only,
            device=device,
        )
        dynamics._record_batch_change(empty, empty_indices)
        assert dynamics._pending_graph_indices is None
        dynamics._record_batch_change(previous, empty_indices)
        assert dynamics._pending_graph_indices.tolist() == [-1] * 4

    def test_change_before_initial_admission(self, device):
        """Retained graphs have no hook state before the first dispatch."""
        dynamics = _StatefulDynamics(model=_make_model())
        previous = _make_batch(3).to(device)
        retained = torch.tensor([0, 2], device=device)
        current = previous.index_select(retained)
        dynamics._record_batch_change(current, retained)
        assert dynamics._pending_graph_indices.tolist() == [-1, -1]
