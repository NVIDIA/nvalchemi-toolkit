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
Tests for fused stage execution strategy components.

Tests cover ConvergenceHook and FusedStage for the single-GPU execution
model where multiple dynamics engines share a batch.
"""

from __future__ import annotations

import secrets
import warnings
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._dynamo.utils import counters

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import NVE
from nvalchemi.dynamics.base import (
    BaseDynamics,
    BufferConfig,
    ConvergenceHook,
    DistributedPipeline,
    DynamicsStage,
    FusedStage,
    Hook,
    _CommunicationMixin,
)
from nvalchemi.dynamics.demo import DemoDynamics
from nvalchemi.dynamics.hooks import ConvergedSnapshotHook
from nvalchemi.dynamics.sinks import HostMemory
from nvalchemi.hooks import DynamicsContext
from nvalchemi.models.base import BaseModelMixin, ModelConfig
from nvalchemi.models.demo import DemoModel, DemoModelWrapper

# -----------------------------------------------------------------------------
# DemoModelWrapper Subclasses for Testing
# -----------------------------------------------------------------------------


class CountingDemoModel(DemoModelWrapper):
    """DemoModelWrapper that tracks forward pass calls."""

    # TODO: refactor this just to use register hook

    def __init__(self) -> None:
        super().__init__(DemoModel())
        self.forward_count = 0

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Increment counter and delegate to parent."""
        self.forward_count += 1
        return super().forward(*args, **kwargs)


class ExtraAtomOutputModel(DemoModelWrapper):
    """DemoModelWrapper returning an unmapped per-atom output.

    Mimics a model like MACE returning ``atomic_energies`` alongside the
    standard keys: an output not in ``_OUTPUT_KEY_TO_BATCH_ATTR``, sized by
    atoms rather than graphs.
    """

    def __init__(self) -> None:
        super().__init__(DemoModel())

    def adapt_output(self, model_output: Any, data: Any) -> Any:
        """Add an unmapped, atom-length output to the standard ones."""
        output = super().adapt_output(model_output, data)
        output["atomic_energies"] = torch.randn(data.positions.shape[0], 1)
        return output


class NonConservativeDemoModel(DemoModelWrapper):
    """DemoModelWrapper with forces computed directly (not via autograd).

    Overrides forward to compute dummy analytical forces (negative of
    embedding gradient direction) so that ``requires_grad`` is not needed
    on positions.
    """

    def __init__(self) -> None:
        super().__init__(DemoModel())
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset({"positions"}),
            neighbor_config=None,
            needs_pbc=False,
        )

    def forward(self, data: Any, **kwargs: Any) -> Any:
        """Compute energies and dummy analytical forces."""
        model_inputs = self.adapt_input(data, **kwargs)
        # Call the underlying DemoModel with compute_forces=False to avoid autograd
        model_inputs["compute_forces"] = False
        model_outputs = self.model(**model_inputs)
        # Add dummy analytical forces (non-zero, non-conservative)
        N = data.positions.shape[0]
        model_outputs["forces"] = torch.randn(
            N, 3, dtype=data.positions.dtype, device=data.positions.device
        )
        return self.adapt_output(model_outputs, data)


class CountingNonConservativeDemoModel(NonConservativeDemoModel):
    """Non-conservative DemoModelWrapper that tracks forward calls."""

    def __init__(self) -> None:
        super().__init__()  # NonConservativeDemoModel.__init__ handles DemoModel()
        self.forward_count = 0

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Increment counter and delegate to parent."""
        self.forward_count += 1
        return super().forward(*args, **kwargs)


class CompilerFriendlyModel(torch.nn.Module, BaseModelMixin):
    """Minimal analytical model for end-to-end compilation tests."""

    def __init__(self) -> None:
        super().__init__()
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            neighbor_config=None,
            needs_pbc=False,
        )

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return no embedding outputs for this test model."""
        return {}

    def compute_embeddings(self, data: Batch) -> Batch:
        """Return the batch unchanged because embeddings are not used."""
        return data

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        """Compute analytical per-atom energies and forces."""
        positions = batch.positions
        return {
            "energy": positions.square().sum(dim=-1, keepdim=True),
            "forces": -2 * positions,
        }


class _NVEReplayModel(CompilerFriendlyModel):
    """Two-atom harmonic model from the CUDA graph replay reproducer."""

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        """Return graph energy and analytical forces."""
        positions = batch.positions
        return {
            "energy": 0.025 * positions.square().sum().reshape(1, 1),
            "forces": -0.05 * positions,
        }


class _CompileNoOpDynamics(BaseDynamics):
    """Dynamics with compile-friendly no-op masked updates."""

    def _masked_pre_update(self, batch: Batch, mask: torch.Tensor) -> None:
        """Skip the pre-update while preserving the fused call boundary."""

    def _masked_post_update(self, batch: Batch, mask: torch.Tensor) -> None:
        """Skip the post-update while preserving the fused call boundary."""


class _RandomSizeAllocationHook:
    """Allocate a tensor whose shape uses non-traceable system randomness."""

    frequency = 1

    def __init__(self, stage: DynamicsStage) -> None:
        self.stage = stage
        self.allocations: list[torch.Tensor] = []

    def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:
        """Allocate and retain a randomly sized tensor on the batch device."""
        if stage == DynamicsStage.ON_ADMISSION:
            assert ctx.previous_graph_indices.tolist() == [-1] * ctx.batch.num_graphs
        size = secrets.randbelow(8) + 1
        self.allocations.append(torch.empty(size, device=ctx.batch.device))


class CompilerFriendlyBatchPtrModel(CompilerFriendlyModel):
    """Analytical model that uses batch pointers to sum per-system energies."""

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        """Sum atomic energies between each system's batch pointers."""
        outputs = super().forward(batch)
        atomic_energies = outputs["energy"].view(-1)
        cumulative = torch.cat(
            (atomic_energies.new_zeros(1), atomic_energies.cumsum(0))
        )
        ptr = batch.batch_ptr
        outputs["energy"] = (cumulative[ptr[1:]] - cumulative[ptr[:-1]]).unsqueeze(-1)
        return outputs


class CompilerFriendlyAutogradModel(CompilerFriendlyModel):
    """Analytical test model declaring positions as an autograd input."""

    def __init__(self) -> None:
        super().__init__()
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset({"forces"}),
            autograd_inputs=frozenset({"positions"}),
            neighbor_config=None,
            needs_pbc=False,
        )


class CompilerFriendlyExtraOutputModel(CompilerFriendlyModel):
    """Analytical compile-safe model also returning an unmapped per-atom output."""

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        """Compute energy, forces, and an unmapped per-atom output."""
        outputs = super().forward(batch)
        outputs["atomic_energies"] = outputs["energy"].clone()
        return outputs


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------


def create_batch_with_status(n_graphs: int = 3, device: str = "cpu") -> Batch:
    """Create a batch with N single-atom molecules for testing."""
    data_list = [
        AtomicData(
            atomic_numbers=torch.tensor([6], dtype=torch.long),
            positions=torch.randn(1, 3),
        )
        for _ in range(n_graphs)
    ]
    batch = Batch.from_data_list(data_list, device=device)
    batch.forces = torch.zeros(batch.num_nodes, 3)
    batch.energy = torch.zeros(batch.num_graphs, 1)
    return batch


def _make_compiled_fused(hook: _RandomSizeAllocationHook) -> FusedStage:
    """Create a full-graph fused stage containing ``hook``."""
    dynamics = _CompileNoOpDynamics(
        model=CompilerFriendlyModel(),
        hooks=[hook],
    )
    return FusedStage(
        sub_stages=[(0, dynamics)],
        compile_step=True,
        compile_kwargs={"backend": "eager", "fullgraph": True},
        device_type="cpu",
    )


# -----------------------------------------------------------------------------
# TrackingDynamics for FusedStage tests
# -----------------------------------------------------------------------------


class _CompileNoOpDynamics(BaseDynamics):
    """Dynamics with capture-safe masked no-op updates."""

    def _masked_pre_update(self, batch: Batch, mask: torch.Tensor) -> None:
        """Skip pre-update work."""

    def _masked_post_update(self, batch: Batch, mask: torch.Tensor) -> None:
        """Skip post-update work."""


class TrackingDynamics(BaseDynamics):
    """Dynamics subclass that tracks which samples were updated."""

    def __init__(self, model: BaseModelMixin, **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self.updated_masks: list[torch.Tensor] = []

    def _masked_pre_update(
        self,
        batch: Batch,
        mask: torch.Tensor,
    ) -> None:
        """Record the mask instead of performing actual updates."""
        self.updated_masks.append(mask.clone())


# -----------------------------------------------------------------------------
# TestConvergenceHook
# -----------------------------------------------------------------------------


class TestConvergenceHook:
    """Tests for the ConvergenceHook class."""

    def setup_method(self) -> None:
        """Set up test fixtures before each test method."""
        self.model = DemoModelWrapper(DemoModel())

    def test_satisfies_hook_protocol(self) -> None:
        """ConvergenceHook should satisfy the Hook protocol."""
        hook = ConvergenceHook()
        assert isinstance(hook, Hook)

    def test_default_attributes(self) -> None:
        """ConvergenceHook should have correct default attributes."""
        hook = ConvergenceHook()
        assert hook.frequency == 1
        assert hook.stage == DynamicsStage.AFTER_STEP
        # Default criteria uses forces with norm reduction and threshold 0.05
        assert len(hook.criteria) == 1
        assert hook.criteria[0].key == "forces"
        assert hook.criteria[0].threshold == 0.05
        assert hook.criteria[0].reduce_op == "norm"
        # Default status migration is disabled
        assert hook.source_status is None
        assert hook.target_status is None

    def test_migrates_converged_samples(self) -> None:
        """Hook should migrate all converged samples with matching status."""
        batch = create_batch_with_status(n_graphs=3)
        # All converged (force norms below 0.05), all with source_status=0
        batch.forces = torch.tensor([[0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0]])
        batch.status = torch.tensor([0, 0, 0])

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        # All should be migrated to status=1
        assert (batch.status == 1).all()

    def test_ignores_wrong_status(self) -> None:
        """Hook should ignore converged samples with wrong source_status."""
        batch = create_batch_with_status(n_graphs=3)
        # All converged (force norms below 0.05), but source_status=2 doesn't match
        batch.forces = torch.tensor([[0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0]])
        batch.status = torch.tensor([2, 2, 2])

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        # All should remain at status=2
        assert (batch.status == 2).all()

    def test_ignores_unconverged(self) -> None:
        """Hook should ignore samples that haven't converged."""
        batch = create_batch_with_status(n_graphs=3)
        # All have correct status, but force norms too high
        batch.forces = torch.tensor([[0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]])
        batch.status = torch.tensor([0, 0, 0])

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        # All should remain at status=0
        assert (batch.status == 0).all()

    def test_mixed_batch(self) -> None:
        """Hook should correctly handle mixed convergence and status."""
        batch = create_batch_with_status(n_graphs=4)
        # Sample 0: converged AND correct status -> migrate
        # Sample 1: converged but wrong status -> no migrate
        # Sample 2: not converged but correct status -> no migrate
        # Sample 3: not converged and wrong status -> no migrate
        batch.forces = torch.tensor(
            [[0.01, 0, 0], [0.01, 0, 0], [0.1, 0, 0], [0.1, 0, 0]]
        )
        batch.status = torch.tensor([0, 2, 0, 2])

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        expected = torch.tensor([1, 2, 0, 2])
        assert torch.equal(batch.status, expected)

    def test_custom_threshold(self) -> None:
        """Hook should use custom threshold correctly."""
        batch = create_batch_with_status(n_graphs=3)
        batch.forces = torch.tensor([[0.01, 0, 0], [0.05, 0, 0], [0.1, 0, 0]])
        batch.status = torch.tensor([0, 0, 0])

        # Use higher threshold - all should converge
        hook = ConvergenceHook.from_fmax(0.2, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        assert (batch.status == 1).all()

    def test_no_forces_raises_key_error(self) -> None:
        """Hook should raise KeyError if batch has no forces attribute.

        Migration statuses are set so the hook evaluates its criteria;
        without them ``__call__`` is a no-op and never touches the batch.
        """
        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])
        batch.forces = None  # Clear forces

        hook = ConvergenceHook(source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)

        with pytest.raises(KeyError, match="forces"):
            hook(ctx, DynamicsStage.AFTER_STEP)

    def test_no_status_is_noop(self) -> None:
        """Hook should be a no-op if batch has no status attribute."""
        batch = create_batch_with_status(n_graphs=3)
        batch.forces = torch.tensor([[0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0]])
        # No status attribute - delete it if it exists
        if hasattr(batch, "status"):
            delattr(batch, "status")

        hook = ConvergenceHook()
        ctx = DynamicsContext(batch=batch, step_count=0)

        # Should not raise, just no-op
        hook(ctx, DynamicsStage.AFTER_STEP)

    def test_1d_status_tensor(self) -> None:
        """Hook should handle 1D status tensor (shape (B,))."""
        batch = create_batch_with_status(n_graphs=3)
        batch.forces = torch.tensor([[0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0]])
        batch.status = torch.tensor([0, 0, 0])  # 1D tensor

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        assert (batch.status == 1).all()

    def test_2d_status_tensor(self) -> None:
        """Hook should handle 2D status tensor (shape (B, 1))."""
        batch = create_batch_with_status(n_graphs=3)
        batch.forces = torch.tensor([[0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0]])
        batch.status = torch.tensor([[0], [0], [0]])  # (B, 1)

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        # Should have updated all to 1 (in-place on the original tensor)
        assert (batch.status.view(-1) == 1).all()

    def test_reprime_pending_blocks_status_migration(self) -> None:
        """Graphs awaiting fresh model outputs must not migrate on stale convergence data."""
        batch = create_batch_with_status(n_graphs=2)
        batch.forces = torch.tensor([[0.01, 0, 0], [0.01, 0, 0]])
        batch.status = torch.tensor([0, 0])
        batch.reprime_pending = torch.tensor([[True], [False]])

        hook = ConvergenceHook.from_fmax(0.05, source_status=0, target_status=1)
        ctx = DynamicsContext(batch=batch, step_count=0)
        hook(ctx, DynamicsStage.AFTER_STEP)

        assert batch.status.tolist() == [0, 1]

        batch.reprime_pending.zero_()
        hook(ctx, DynamicsStage.AFTER_STEP)

        assert batch.status.tolist() == [1, 1]


# -----------------------------------------------------------------------------
# TestFusedStage
# -----------------------------------------------------------------------------


class TestFusedStage:
    """Tests for the FusedStage class."""

    def setup_method(self) -> None:
        """Set up test fixtures before each test method.

        Uses NonConservativeDemoModel because tests that call compute() followed
        by masked_update() fail with conservative models (compute enables grads
        on positions, which then conflicts with masked_update's in-place ops).
        """
        self.model = NonConservativeDemoModel()

    def test_plus_operator_creates_fused_stage(self) -> None:
        """BaseDynamics + BaseDynamics should create FusedStage."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)

        fused = dyn1 + dyn2

        assert isinstance(fused, FusedStage)
        assert len(fused.sub_stages) == 2

    def test_plus_operator_preserves_grouped_mode(self) -> None:
        """Grouped mode should propagate through fused-stage composition."""
        dyn1 = BaseDynamics(model=self.model, by_group=True)
        dyn2 = BaseDynamics(model=self.model, by_group=True)
        dyn3 = BaseDynamics(model=self.model, by_group=True)

        fused = dyn1 + dyn2
        appended = fused + dyn3

        assert fused.by_group is True
        assert appended.by_group is True

    def test_auto_assigned_status_codes(self) -> None:
        """Sub-stages should have auto-assigned status codes 0, 1, ..."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)

        fused = dyn1 + dyn2

        assert fused.sub_stages[0][0] == 0
        assert fused.sub_stages[1][0] == 1

    def test_exit_status_auto_set(self) -> None:
        """exit_status should auto-set to len(sub_stages)."""
        dynamics1 = BaseDynamics(model=self.model)
        dynamics2 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics1), (1, dynamics2)])

        assert fused.exit_status == 2

    def test_single_forward_pass(self) -> None:
        """FusedStage should only call model forward once per step."""
        model = CountingNonConservativeDemoModel()
        dynamics1 = TrackingDynamics(model=model)
        dynamics2 = TrackingDynamics(model=model)

        fused = FusedStage(sub_stages=[(0, dynamics1), (1, dynamics2)])

        batch = create_batch_with_status(n_graphs=4)
        batch.status = torch.tensor([0, 0, 1, 1])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1, 0.1])

        fused._forces_primed = True
        fused.step(batch)

        assert model.forward_count == 1

    def test_masked_updates_correct_indices(self) -> None:
        """Dispatch updates and publish mixed-dtype outputs to active rows."""
        self.model.double()
        dynamics0 = TrackingDynamics(model=self.model)
        dynamics1 = TrackingDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=4)
        batch.status = torch.tensor([0, 1, 0, 2])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1, 0.1])
        batch.energy.fill_(-13.0)
        active_graph_mask = batch.status < fused.exit_status

        fused.step(batch)

        # dynamics0 should get mask for indices 0, 2
        assert len(dynamics0.updated_masks) == 1
        expected_mask0 = torch.tensor([True, False, True, False])
        assert torch.equal(dynamics0.updated_masks[0], expected_mask0)

        # dynamics1 should get mask for indices 1, 3
        assert len(dynamics1.updated_masks) == 1
        expected_mask1 = torch.tensor([False, True, False, False])
        assert torch.equal(dynamics1.updated_masks[0], expected_mask1)

        assert fused._last_outputs is not None
        assert fused._last_outputs["energy"].dtype == torch.float64
        assert batch.energy.dtype == torch.float32
        torch.testing.assert_close(
            batch.energy[active_graph_mask],
            fused._last_outputs["energy"][active_graph_mask].to(batch.energy.dtype),
        )
        torch.testing.assert_close(
            batch.energy[~active_graph_mask],
            torch.full_like(batch.energy[~active_graph_mask], -13.0),
        )

    def test_reprime_on_entry_delays_only_transitioning_samples(self) -> None:
        """New samples wait one iteration for force repriming while other samples continue."""

        class _MaskHook:
            frequency = 1

            def __init__(self, stage: DynamicsStage) -> None:
                self.stage = stage
                self.active_masks: list[torch.Tensor] = []

            def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:
                self.active_masks.append(ctx.active_graph_mask.clone())

        dynamics0 = TrackingDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook(
                criteria={"key": "energy_change", "threshold": 0.5}
            ),
        )
        target_pre_hook = _MaskHook(DynamicsStage.BEFORE_PRE_UPDATE)
        target_compute_hook = _MaskHook(DynamicsStage.AFTER_COMPUTE)
        dynamics1 = TrackingDynamics(
            model=self.model,
            n_steps=2,
            hooks=[target_pre_hook, target_compute_hook],
            reprime_on_entry=True,
        )
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 1])
        batch.energy_change = torch.tensor([0.0, 1.0, 1.0])
        batch.velocities = torch.ones(batch.num_nodes, 3)

        fused.step(batch)

        assert batch.status.tolist() == [1, 0, 1]
        assert batch.reprime_pending.view(-1).tolist() == [True, False, False]
        assert torch.equal(batch.velocities, torch.ones_like(batch.velocities))
        assert batch.n_steps_counter_1.view(-1).tolist() == [0, 0, 1]

        fused.step(batch)

        assert dynamics1.updated_masks[-1].tolist() == [False, False, True]
        assert target_pre_hook.active_masks[-1].tolist() == [False, False, True]
        assert target_compute_hook.active_masks[-1].tolist() == [True, False, True]
        assert batch.reprime_pending.view(-1).tolist() == [False, False, False]
        assert batch.n_steps_counter_1.view(-1).tolist() == [0, 0, 0]
        assert batch.status.tolist() == [1, 0, fused.exit_status]

        fused.step(batch)

        assert dynamics1.updated_masks[-1].tolist() == [True, False, False]
        assert batch.n_steps_counter_1.view(-1).tolist() == [1, 0, 0]
        assert batch.status.tolist() == [1, 0, fused.exit_status]

    @pytest.mark.parametrize("position", [0.0, 10.0], ids=["zero_force", "large_force"])
    def test_n_steps_sub_stages_run_full_budget(self, position: float) -> None:
        """Sub-stages with ``n_steps`` and no convergence hook run exactly
        ``n_steps`` steps per system, at every position in the fused stage.

        Zero forces satisfy the default ``fmax`` criterion, which must not
        end a sub-stage that declares no convergence criterion.
        """
        budgets = [3, 2, 4]
        stages = [
            TrackingDynamics(model=CompilerFriendlyModel(), n_steps=n) for n in budgets
        ]
        fused = FusedStage(sub_stages=list(enumerate(stages)))
        batch = create_batch_with_status(n_graphs=3)
        batch.positions.fill_(position)  # CompilerFriendlyModel: forces = -2 * r
        batch.status = torch.tensor([0, 1, 2])

        for _ in range(2 * sum(budgets)):
            fused.step(batch)
        steps_per_stage = torch.stack(
            [torch.stack(stage.updated_masks).sum(dim=0) for stage in stages], dim=1
        )

        assert steps_per_stage.tolist() == [[3, 2, 4], [0, 2, 4], [0, 0, 4]]
        assert batch.status.tolist() == [fused.exit_status] * 3

    @pytest.mark.parametrize(
        ("first_kwargs", "warns"),
        [
            ({}, True),
            ({"n_steps": 5}, False),
            ({"convergence_hook": ConvergenceHook.from_fmax(0.05)}, False),
            (
                {
                    "hooks": [
                        ConvergenceHook.from_fmax(
                            0.05, source_status=0, target_status=1
                        )
                    ]
                },
                False,
            ),
            (
                {"hooks": [ConvergenceHook.from_fmax(0.05, source_status=0)]},
                True,
            ),
        ],
        ids=[
            "nothing",
            "n_steps",
            "convergence_hook",
            "own_migration_hook",
            "hook_without_target",
        ],
    )
    def test_warns_when_sub_stage_cannot_hand_over(
        self, first_kwargs: dict[str, Any], warns: bool
    ) -> None:
        """A non-final sub-stage with no way to move systems on is reported."""
        first = BaseDynamics(model=self.model, **first_kwargs)
        last = BaseDynamics(model=self.model)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            FusedStage(sub_stages=[(0, first), (1, last)])

        messages = [str(w.message) for w in caught]
        assert any("never move to the next sub-stage" in m for m in messages) == warns

    @pytest.mark.parametrize("invalid", [None, 0, 1, {1}, "false"])
    def test_dynamics_reprime_on_entry_requires_bool(self, invalid) -> None:
        """A dynamics rejects a non-bool reprime_on_entry."""
        with pytest.raises(TypeError, match="reprime_on_entry must be a bool"):
            BaseDynamics(model=self.model, reprime_on_entry=invalid)

    def test_fused_stage_rejects_reprime_on_entry(self) -> None:
        """The reprime flag belongs on the sub-stage dynamics, not the fused stage."""
        sub_stages = [(0, BaseDynamics(model=self.model))]
        with pytest.raises(TypeError, match="sub-stage dynamics"):
            FusedStage(sub_stages=sub_stages, reprime_on_entry={0})

    def test_add_derives_reprime_status_codes_from_sub_stages(self) -> None:
        """The + operator picks up reprime_on_entry from the sub-stage dynamics."""
        a = BaseDynamics(model=self.model)
        b = BaseDynamics(model=self.model, reprime_on_entry=True)
        fused = a + b
        assert fused._reprime_status_codes == frozenset({1})
        # Pipeline arrivals enter status 0, which did not opt in.
        assert fused.reprime_on_entry is False

    def test_convergence_migration_auto_registered(self) -> None:
        """ConvergenceHook should be auto-registered between adjacent sub-stages."""
        # Use a high threshold so DemoModel forces always trigger convergence
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )
        dynamics1 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        fused.step(batch)

        # All should have migrated to status=1 via auto-registered ConvergenceHook
        assert (batch.status == 1).all()

    def test_single_stage_auto_registers_migration_hook(self) -> None:
        """Single-stage FusedStage with convergence_hook auto-registers 0 -> exit_status."""
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        fused.step(batch)

        assert (batch.status == fused.exit_status).all()

    def test_single_stage_no_convergence_hook_skips_auto_registration(self) -> None:
        """Single-stage FusedStage without convergence_hook skips migration hook."""
        dynamics0 = BaseDynamics(model=self.model)

        conv_hooks_before = [
            h
            for h in dynamics0.hooks
            if isinstance(h, ConvergenceHook) and h.source_status is not None
        ]

        FusedStage(sub_stages=[(0, dynamics0)])

        conv_hooks_after = [
            h
            for h in dynamics0.hooks
            if isinstance(h, ConvergenceHook) and h.source_status is not None
        ]
        assert len(conv_hooks_after) == len(conv_hooks_before)

    def test_single_stage_converged_snapshot_no_overflow(self) -> None:
        """ConvergedSnapshotHook must not overflow when converged samples graduate."""
        n_graphs = 3
        sink = HostMemory(capacity=n_graphs)
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
            hooks=[ConvergedSnapshotHook(sink=sink)],
        )

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=n_graphs)
        batch.status = torch.tensor([0, 0, 0])

        for _ in range(3):
            fused.step(batch)

        assert len(sink) == n_graphs

    def test_all_complete_true(self) -> None:
        """all_complete should return True when all samples at exit status."""
        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([2, 2, 2])

        result = FusedStage.all_complete(batch, exit_status=2)
        assert result is True

    def test_all_complete_false(self) -> None:
        """all_complete should return False when not all samples at exit."""
        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([2, 1, 2])

        result = FusedStage.all_complete(batch, exit_status=2)
        assert result is False

    def test_run_stops_on_convergence(self) -> None:
        """run() should stop when all samples reach exit_status."""
        model = CountingNonConservativeDemoModel()
        dynamics = BaseDynamics(model=model)
        # Register convergence hook: migrate 0 -> 1 with high threshold
        # so DemoModel forces always trigger convergence
        hook = ConvergenceHook.from_fmax(1e6, source_status=0, target_status=1)
        dynamics.register_hook(hook)

        fused = FusedStage(sub_stages=[(0, dynamics)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        fused.run(batch)

        assert fused.step_count == 1
        assert model.forward_count == 2

    def test_run_stops_early_on_exit_status(self) -> None:
        """run() should stop early when all reach exit status."""
        dynamics0 = BaseDynamics(model=self.model)

        # Create single-stage fused, auto-registered hook migrates 0 -> 1
        fused = FusedStage(sub_stages=[(0, dynamics0)])
        # Manually register hook with high threshold so forces always converge
        hook = ConvergenceHook.from_fmax(1e6, source_status=0, target_status=1)
        dynamics0.register_hook(hook)

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        # exit_status is 1 (len(sub_stages) == 1)
        fused.run(batch)

        # Should stop after 1 step since all migrate to exit_status=1
        assert fused.step_count == 1

    def test_run_matches_standalone_dynamics(self) -> None:
        """Single-stage fused and standalone runs have identical trajectories."""
        model = CompilerFriendlyModel()
        standalone = DemoDynamics(model=model, n_steps=3, dt=0.1)
        fused_dynamics = DemoDynamics(model=model, n_steps=3, dt=0.1)
        fused = FusedStage(sub_stages=[(0, fused_dynamics)])

        standalone_batch = create_batch_with_status(n_graphs=3)
        standalone_batch.status = torch.zeros(3, dtype=torch.long)
        standalone_batch.velocities = torch.arange(9, dtype=torch.float32).view(3, 3)
        fused_batch = standalone_batch.clone()

        standalone.run(standalone_batch)
        fused.run(fused_batch)

        torch.testing.assert_close(fused_batch.positions, standalone_batch.positions)
        torch.testing.assert_close(fused_batch.velocities, standalone_batch.velocities)
        torch.testing.assert_close(fused_batch.forces, standalone_batch.forces)

    def test_step_increments_count(self) -> None:
        """step() should increment step_count."""
        dynamics = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics)])

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 0])
        batch.fmax = torch.tensor([0.5, 0.5])

        assert fused.step_count == 0

        fused.step(batch)
        assert fused.step_count == 1

        fused.step(batch)
        assert fused.step_count == 2

    @pytest.mark.parametrize(
        "model_cls", [CompilerFriendlyModel, CompilerFriendlyBatchPtrModel]
    )
    def test_refill_priming_is_fullgraph_compile_safe(
        self, model_cls: type[CompilerFriendlyModel]
    ) -> None:
        """Compiled refill supports models with lazy batch-pointer access."""
        torch.compiler.reset()
        try:
            model = model_cls()
            sampler = MagicMock(by_group=False)
            del sampler.assemble_samples
            sampler.max_atoms = sampler.max_edges = sampler.max_batch_size = None
            sampler.request_replacements_budget.return_value = [
                AtomicData(atomic_numbers=torch.tensor([6]), positions=torch.ones(1, 3))
            ]
            fused = FusedStage(
                sub_stages=[(0, _CompileNoOpDynamics(model=model, n_steps=10))],
                sampler=sampler,
                compile_step=True,
                compile_kwargs={"backend": "eager", "fullgraph": True},
                device_type="cpu",
            )
            batch = create_batch_with_status(n_graphs=2)
            fused.step(batch)
            batch.status[1] = fused.exit_status
            batch = fused.refill_check(batch, fused.exit_status)
            assert batch.reprime_pending.view(-1).tolist() == [False, True]
            with patch.object(
                fused, "_prime_forces", wraps=fused._prime_forces
            ) as prime:
                fused.step(batch)
            assert prime.call_count == 0
            assert not batch.reprime_pending.any()
            assert batch.n_steps_counter_0.view(-1).tolist() == [2, 0]
            torch.testing.assert_close(batch.forces, -2 * batch.positions)
            fused.step(batch)
            assert batch.n_steps_counter_0.view(-1).tolist() == [3, 1]
        finally:
            torch.compiler.reset()

    def test_reprime_on_entry_is_fullgraph_compile_safe(self) -> None:
        """Compiled fused steps support transition and delayed reprime masks."""
        torch.compiler.reset()
        try:
            model = CompilerFriendlyModel()
            dynamics0 = _CompileNoOpDynamics(
                model=model,
                convergence_hook=ConvergenceHook.from_fmax(1e6),
                device_type="cpu",
            )
            dynamics1 = _CompileNoOpDynamics(
                model=model,
                convergence_hook=ConvergenceHook.from_fmax(1e6),
                device_type="cpu",
                reprime_on_entry=True,
            )
            fused = FusedStage(
                sub_stages=[(0, dynamics0), (1, dynamics1)],
                compile_step=True,
                compile_kwargs={"backend": "eager", "fullgraph": True},
                device_type="cpu",
            )
            batch = create_batch_with_status(n_graphs=1)
            batch.velocities = torch.ones(batch.num_nodes, 3)

            fused.step(batch)
            assert batch.status.item() == 1
            assert batch.reprime_pending.item()
            assert torch.equal(batch.velocities, torch.ones_like(batch.velocities))

            fused.step(batch)
            assert not batch.reprime_pending.item()
            assert batch.status.item() == fused.exit_status
        finally:
            torch.compiler.reset()

    def test_compile_step_creates_compiled_callable(self) -> None:
        """compile_step=True should replace step with compiled callable."""
        dynamics = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics)], compile_step=True)

        # Verify that _compiled_step is set (compiled function)
        assert fused._compiled_step is not None
        assert callable(fused._compiled_step)

    def test_random_size_allocation_on_admission_is_compile_safe(self) -> None:
        """ON_ADMISSION allocation should run before the compiled step."""
        torch.compiler.reset()
        try:
            # System randomness is deliberately not traceable. This hook
            # would be unsafe at a per-step stage such as BEFORE_STEP.
            hook = _RandomSizeAllocationHook(DynamicsStage.ON_ADMISSION)
            fused = _make_compiled_fused(hook)

            fused.step(create_batch_with_status(n_graphs=1))

            assert len(hook.allocations) == 1
            assert 1 <= hook.allocations[0].numel() <= 8
            assert fused.step_count == 1
        finally:
            torch.compiler.reset()

    @pytest.mark.slow
    def test_compiled_step_executes_on_cuda(self, gpu_device: str) -> None:
        """A compiled fused step should execute with CUDA-graph capture."""
        torch.compiler.reset()
        counters.clear()

        try:
            with torch.compiler.config.patch(force_disable_caches=True):
                model = CompilerFriendlyAutogradModel().to(gpu_device)
                dynamics = BaseDynamics(model=model, device_type="cuda")
                fused = FusedStage(
                    sub_stages=[(0, dynamics)],
                    compile_step=True,
                    compile_kwargs={"mode": "reduce-overhead"},
                    device_type="cuda",
                )
                batch = create_batch_with_status(n_graphs=3, device=gpu_device)
                expected_positions = batch.positions.clone()

                with fused:
                    for _ in range(3):
                        fused.step(batch)
                        assert not batch.positions.requires_grad
                torch.cuda.synchronize()

                assert fused.step_count == 3
                assert counters["inductor"]["cudagraph_skips"] == 0
                torch.testing.assert_close(batch.positions, expected_positions)
                torch.testing.assert_close(batch.forces, -2 * expected_positions)
                torch.testing.assert_close(
                    batch.energy,
                    expected_positions.square().sum(dim=-1, keepdim=True),
                )
        finally:
            counters.clear()
            torch.compiler.reset()

    @pytest.mark.slow
    def test_nve_cuda_graph_replay_matches_eager(self, gpu_device: str) -> None:
        """Match a moving NVE trajectory through repeated Inductor replays."""
        options = {"device": gpu_device, "dtype": torch.float32}
        replays: dict[torch.cuda.CUDAGraph, set[int]] = {}
        step = 0
        replay = torch.cuda.CUDAGraph.replay

        def record_replay(graph: torch.cuda.CUDAGraph) -> None:
            replays.setdefault(graph, set()).add(step)
            replay(graph)

        def trajectory(compiled: bool) -> list[tuple[torch.Tensor, torch.Tensor]]:
            nonlocal step
            data = AtomicData(
                positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], **options),
                atomic_numbers=torch.full((2,), 6, device=gpu_device),
                forces=torch.zeros((2, 3), **options),
                energy=torch.zeros((1, 1), **options),
            )
            data.use_default_masses()
            data.add_node_property(
                "velocities",
                torch.tensor([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]], **options),
            )
            batch = Batch.from_data_list([data], device=gpu_device)
            stage = FusedStage(
                sub_stages=[
                    (0, NVE(_NVEReplayModel(), dt=1.0, device_type=gpu_device))
                ],
                device_type=gpu_device,
                exit_status=1,
                compile_step=compiled,
                compile_kwargs={"fullgraph": True, "mode": "reduce-overhead"},
            )
            frames = []
            with stage:
                for step in range(1, 9):
                    if compiled:
                        torch.compiler.cudagraph_mark_step_begin()
                    batch, _ = stage.step(batch)
                    frames.append((batch.positions.cpu(), batch.velocities.cpu()))
            return frames

        torch.compiler.reset()
        try:
            eager = trajectory(compiled=False)
            with (
                patch.object(torch.cuda.CUDAGraph, "replay", record_replay),
                torch.compiler.config.patch(force_disable_caches=True),
            ):
                compiled = trajectory(compiled=True)

            # Recording can call replay once, so check for later reuse of the same graph.
            assert any(len(steps) >= 3 for steps in replays.values()), replays
            for i, (expected, actual) in enumerate(
                zip(eager, compiled, strict=True), 1
            ):
                for field, ref, result in zip(
                    ("positions", "velocities"), expected, actual, strict=True
                ):
                    torch.testing.assert_close(
                        result,
                        ref,
                        rtol=1e-6,
                        atol=1e-7,
                        msg=lambda error: f"NVE step {i}, {field}: {error}",
                    )
        finally:
            torch.compiler.reset()

    def test_eager_step_restores_autograd_inputs(self) -> None:
        """An eager fused step should restore its input gradient state."""
        model = CompilerFriendlyAutogradModel()
        dynamics = BaseDynamics(model=model, device_type="cpu")
        fused = FusedStage(
            sub_stages=[(0, dynamics)],
            compile_step=False,
            device_type="cpu",
        )
        batch = create_batch_with_status(n_graphs=3)

        fused.step(batch)

        assert not batch.positions.requires_grad

    def test_fused_stage_or_produces_pipeline(self) -> None:
        """FusedStage | BaseDynamics should produce DistributedPipeline."""
        dynamics1 = BaseDynamics(model=self.model)
        dynamics2 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics1)])

        pipeline = fused | dynamics2

        assert isinstance(pipeline, DistributedPipeline)
        assert len(pipeline.stages) == 2

    def test_fused_stage_plus_appends_sub_stage(self) -> None:
        """FusedStage + BaseDynamics should append sub-stage."""
        dynamics1 = BaseDynamics(model=self.model)
        dynamics2 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics1)])

        fused2 = fused + dynamics2

        assert isinstance(fused2, FusedStage)
        assert len(fused2.sub_stages) == 2
        assert fused2.sub_stages[0][0] == 0
        assert fused2.sub_stages[1][0] == 1

    def test_add_raises_when_self_not_basedynamics(self) -> None:
        """__add__ raises TypeError when self is not BaseDynamics.

        Uses a standalone _CommunicationMixin instance to verify the type
        guard on __add__. The mixin is NOT a BaseDynamics instance.
        """
        mixin = _CommunicationMixin()  # Not a BaseDynamics instance
        dynamics = BaseDynamics(model=self.model)

        with pytest.raises(
            TypeError, match="Both operands of \\+ must be BaseDynamics"
        ):
            mixin + dynamics

    def test_add_raises_when_other_not_basedynamics(self) -> None:
        """__add__ raises TypeError when other is not BaseDynamics.

        Uses a standalone _CommunicationMixin instance to verify the type
        guard on __add__. The mixin is NOT a BaseDynamics instance.
        """
        dynamics = BaseDynamics(model=self.model)
        mixin = _CommunicationMixin()  # Not a BaseDynamics instance

        with pytest.raises(
            TypeError, match="Both operands of \\+ must be BaseDynamics"
        ):
            dynamics + mixin

    def test_fused_add_raises_when_other_not_basedynamics(self) -> None:
        """FusedStage.__add__ raises TypeError when other is not BaseDynamics.

        Uses a standalone _CommunicationMixin instance to verify the type
        guard on FusedStage.__add__. The mixin is NOT a BaseDynamics instance.
        """
        dynamics1 = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics1)])
        mixin = _CommunicationMixin()  # Not a BaseDynamics instance

        with pytest.raises(TypeError, match="other must be a BaseDynamics instance"):
            fused + mixin

    def test_empty_status_mask_is_noop_update(self) -> None:
        """An all-False stage mask must leave positions/velocities untouched.

        The masked update is invoked unconditionally (a data-dependent
        ``if mask.any():`` would break full-graph compilation) but must be
        a strict no-op for samples outside the stage's status.
        """
        dynamics0 = TrackingDynamics(model=self.model)
        dynamics1 = TrackingDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        # All samples have status=1, none have status=0
        batch.status = torch.tensor([1, 1, 1])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused.step(batch)

        # dynamics0 is called with an all-False mask (branchless dispatch).
        assert len(dynamics0.updated_masks) == 1
        assert not dynamics0.updated_masks[0].any()

        # dynamics1 processed every sample.
        assert len(dynamics1.updated_masks) == 1
        assert dynamics1.updated_masks[0].all()

    def test_three_stage_fusion(self) -> None:
        """FusedStage should support three or more sub-stages."""
        dyn0 = TrackingDynamics(model=self.model)
        dyn1 = TrackingDynamics(model=self.model)
        dyn2 = TrackingDynamics(model=self.model)

        fused = dyn0 + dyn1 + dyn2

        assert isinstance(fused, FusedStage)
        assert len(fused.sub_stages) == 3
        assert fused.sub_stages[0][0] == 0
        assert fused.sub_stages[1][0] == 1
        assert fused.sub_stages[2][0] == 2
        assert fused.exit_status == 3

    def test_convergence_hooks_chain_through_stages(self) -> None:
        """Samples should migrate through stages via auto-registered hooks.

        When all samples are converged, they migrate through all stages
        within a single step since hooks fire sequentially in AFTER_STEP.
        With 3 sub-stages (0, 1, 2), hooks 0->1 and 1->2 are auto-registered.
        """
        # Use high-threshold convergence hooks so DemoModel forces always converge
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )
        dynamics1 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )
        dynamics2 = BaseDynamics(model=self.model)

        # Create 3-stage fused: auto-hooks 0->1 and 1->2 are registered
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1), (2, dynamics2)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        # Hooks fire sequentially in AFTER_STEP, so converged samples
        # cascade through all stages within a single step: 0 -> 1 -> 2
        # Note: No hook for 2->3 (exit_status) since 3 is not a sub-stage
        fused.step(batch)
        assert (batch.status == 2).all()

    def test_reprime_entry_converges_after_force_refresh(self) -> None:
        """A configured entry may converge after its reprime compute."""
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )
        dynamics1 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
            reprime_on_entry=True,
        )
        dynamics2 = BaseDynamics(model=self.model)
        fused = FusedStage(
            sub_stages=[(0, dynamics0), (1, dynamics1), (2, dynamics2)],
        )
        batch = create_batch_with_status(n_graphs=1)
        batch.status = torch.tensor([0])

        fused.step(batch)
        assert batch.status.item() == 1
        assert batch.reprime_pending.item()

        fused.step(batch)
        assert batch.status.item() == 2
        assert not batch.reprime_pending.item()

    def test_force_priming_does_not_count_as_a_stage_step(self) -> None:
        """A force-priming iteration does not advance the stage step counter."""
        fused = FusedStage(
            sub_stages=[
                (0, BaseDynamics(model=self.model, n_steps=1)),
                (1, BaseDynamics(model=self.model, n_steps=1, reprime_on_entry=True)),
                (2, BaseDynamics(model=self.model)),
            ],
        )
        batch = create_batch_with_status(n_graphs=1)
        batch.status = torch.tensor([0])

        fused.step(batch)

        # The graph completes stage 0 and enters stage 1. It must refresh its
        # forces before stage 1 can perform its first dynamics update.
        assert batch.status.item() == 1
        assert batch.reprime_pending.item()
        assert batch.n_steps_counter_1.item() == 0

        fused.step(batch)

        # This iteration only refreshes the forces. No stage-1 dynamics update
        # occurred, so the stage-1 step counter must remain unchanged.
        assert batch.status.item() == 1
        assert not batch.reprime_pending.item()
        assert batch.n_steps_counter_1.item() == 0

        fused.step(batch)

        # The graph now performs its first stage-1 update. Since stage 1 has
        # n_steps=1, it immediately advances to stage 2.
        assert batch.status.item() == 2

    def test_compile_method_creates_compiled_callable(self) -> None:
        """Calling .compile() on an uncompiled FusedStage sets _compiled_step."""
        dynamics = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics)])

        assert fused._compiled_step is None

        result = fused.compile()

        assert fused._compiled_step is not None
        assert callable(fused._compiled_step)
        assert result is fused  # fluent API

    def test_compile_method_merges_kwargs(self) -> None:
        """compile() merges kwargs with init compile_kwargs."""
        dynamics = BaseDynamics(model=self.model)
        fused = FusedStage(
            sub_stages=[(0, dynamics)],
            compile_kwargs={"fullgraph": False, "dynamic": True},
        )

        with patch("torch.compile", return_value=lambda b: b) as mock_compile:
            fused.compile(fullgraph=True)

        # fullgraph=True from compile() should override fullgraph=False from init
        mock_compile.assert_called_once_with(
            fused._step_impl, fullgraph=True, dynamic=True
        )
        assert fused.compile_kwargs == {"fullgraph": True, "dynamic": True}

    def test_compile_method_sets_compile_step_flag(self) -> None:
        """Calling .compile() sets compile_step = True."""
        dynamics = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics)])

        assert fused.compile_step is False

        fused.compile()

        assert fused.compile_step is True

    def test_add_defers_compilation(self) -> None:
        """FusedStage + dyn should defer compilation, preserving intent."""
        dynamics1 = BaseDynamics(model=self.model)
        dynamics2 = BaseDynamics(model=self.model)
        dynamics3 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics1)], compile_step=True)
        assert fused._compiled_step is not None  # compiled in __init__

        fused2 = fused + dynamics2
        # Compilation deferred: intent preserved but not executed
        assert fused2.compile_step is True
        assert fused2._compiled_step is None

        fused3 = fused2 + dynamics3
        # Still deferred through chaining
        assert fused3.compile_step is True
        assert fused3._compiled_step is None

    def test_enter_triggers_lazy_compile(self) -> None:
        """Entering context on a deferred-compile stage triggers compilation."""
        dynamics1 = BaseDynamics(model=self.model)
        dynamics2 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics1)], compile_step=True)
        fused2 = fused + dynamics2
        assert fused2._compiled_step is None

        # Use CPU so we don't need actual CUDA
        fused2_cpu = FusedStage(
            sub_stages=[
                (0, BaseDynamics(model=self.model, device_type="cpu")),
                (1, BaseDynamics(model=self.model, device_type="cpu")),
            ],
            device_type="cpu",
            compile_step=False,
        )
        fused2_cpu.compile_step = True  # simulate deferred intent

        with fused2_cpu:
            assert fused2_cpu._compiled_step is not None
            assert callable(fused2_cpu._compiled_step)

    def test_enter_no_double_compile(self) -> None:
        """Entering context when already compiled does not recompile."""
        dynamics = BaseDynamics(model=self.model, device_type="cpu")
        fused = FusedStage(
            sub_stages=[(0, dynamics)],
            compile_step=True,
            device_type="cpu",
        )
        first_compiled = fused._compiled_step
        assert first_compiled is not None

        with fused:
            # Should be the same object, not recompiled
            assert fused._compiled_step is first_compiled

    def test_add_chain_defers_all_intermediates(self) -> None:
        """dyn0 + dyn1 + dyn2 with compile intent defers to final stage."""
        dyn0 = BaseDynamics(model=self.model, reprime_on_entry=True)
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)

        # BaseDynamics.__add__ doesn't set compile_step, so start with FusedStage
        fused_compiled = FusedStage(sub_stages=[(0, dyn0)], compile_step=True)
        fused2 = fused_compiled + dyn1
        fused3 = fused2 + dyn2

        # All intermediates should have deferred compilation
        assert fused3.compile_step is True
        assert fused3._compiled_step is None
        assert len(fused3.sub_stages) == 3
        assert fused3._reprime_status_codes == frozenset({0})

        # Explicit compile triggers it
        fused3.compile()
        assert fused3._compiled_step is not None

    def test_fused_stage_inherits_n_steps(self) -> None:
        """Verify FusedStage stores n_steps inherited from BaseDynamics."""
        dynamics = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics)], n_steps=100)
        assert fused.n_steps == 100

    def test_fused_stage_run_ignores_n_steps(self) -> None:
        """Verify FusedStage.run() terminates by convergence, not n_steps."""
        model = CountingNonConservativeDemoModel()
        dynamics = BaseDynamics(model=model)
        # High threshold so DemoModel forces always trigger convergence
        hook = ConvergenceHook.from_fmax(1e6, source_status=0, target_status=1)
        dynamics.register_hook(hook)

        # Set a large n_steps — should be ignored, convergence stops it early
        fused = FusedStage(sub_stages=[(0, dynamics)], n_steps=10000)

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        fused.run(batch)

        # Should stop after 1 step (convergence), NOT 10000
        assert fused.step_count == 1

    def test_counter_and_hook_graduation_reported_in_exit_converged(self) -> None:
        """Counter and hook graduations in the same step are both reported."""
        dynamics = BaseDynamics(
            model=NonConservativeDemoModel(),
            n_steps=2,
            convergence_hook=ConvergenceHook(
                criteria={"key": "energy_change", "threshold": 0.5}
            ),
        )
        fused = FusedStage(sub_stages=[(0, dynamics)])

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 0])
        batch.energy_change = torch.ones(2)

        batch, exit_converged = fused.step(batch)
        assert exit_converged is None

        # Sample 1 converges via the hook; sample 0 hits the n_steps counter.
        batch.energy_change = torch.tensor([1.0, 0.0])
        batch, exit_converged = fused.step(batch)
        assert batch.status.view(-1).tolist() == [fused.exit_status] * 2
        assert exit_converged is not None
        assert exit_converged.tolist() == [0, 1]
        # Sample 0's counter was reset on migration; sample 1 left via the
        # hook first, so its counter kept step 1's value.
        assert batch.n_steps_counter_0.view(-1).tolist() == [0, 1]


class TestFusedStageExtraOutputLevel:
    """An unmapped model output must land in the level its shape implies."""

    def test_unmapped_per_atom_output_is_placed_at_atoms_level(self) -> None:
        # More atoms than graphs: a per-graph (system-level) mask applied to
        # this tensor would raise a shape mismatch if the output were
        # misallocated at "system" instead of "atoms".
        data_list = [
            AtomicData(
                atomic_numbers=torch.ones(n, dtype=torch.long),
                positions=torch.randn(n, 3),
                forces=torch.zeros(n, 3),
                energy=torch.zeros(1, 1),
            )
            for n in (5, 3)
        ]
        batch = Batch.from_data_list(data_list)
        batch["status"] = torch.zeros(2, 1, dtype=torch.long)
        assert batch.num_nodes != batch.num_graphs

        fused = FusedStage(
            sub_stages=[
                (0, DemoDynamics(model=ExtraAtomOutputModel(), n_steps=1)),
                (1, DemoDynamics(model=ExtraAtomOutputModel(), n_steps=1)),
            ]
        )
        fused.step(batch)

        assert batch._storage._group_name_from_attr("atomic_energies") == "atoms"
        assert batch.atomic_energies.shape[0] == batch.num_nodes
        assert batch._storage.attr_map.group("atomic_energies") == "atoms"

    def test_ambiguous_total_length_raises_instead_of_guessing(self) -> None:
        # Total atom and edge counts coincide (8 == 8) even though their
        # per-graph counts differ (5/3 atoms vs 6/2 edges): total length
        # alone cannot say which group an unregistered length-8 output
        # belongs to, so this must raise rather than silently pick one
        # (which would put edge values at atom rows, or vice versa).
        from nvalchemi.data.level_storage import SegmentedLevelStorage

        data_list = [
            AtomicData(
                atomic_numbers=torch.ones(n, dtype=torch.long),
                positions=torch.randn(n, 3),
                forces=torch.zeros(n, 3),
                energy=torch.zeros(1, 1),
            )
            for n in (5, 3)
        ]
        batch = Batch.from_data_list(data_list)
        batch._storage.groups["edges"] = SegmentedLevelStorage(
            data={"dummy_edge_field": torch.zeros(8, 1)},
            segment_lengths=torch.tensor([6, 2], dtype=torch.int32),
            device=batch.device,
            attr_map=batch._storage.attr_map,
            validate=False,
        )
        assert batch.num_nodes == batch.num_edges == 8

        with pytest.raises(RuntimeError, match="more than one"):
            BaseDynamics._infer_output_group(batch, "some_output", torch.randn(8, 1))

    def test_coinciding_but_matching_per_graph_counts_do_not_raise(self) -> None:
        # Every graph has 2 atoms and 2 edges: totals coincide (6 == 6),
        # but so do per-graph counts, so masking is identical regardless of
        # which group is picked -- not actually ambiguous, must not raise.
        # This is the common small-molecule case (e.g. a 2-atom dimer with
        # one bond represented as 2 directed edges).
        from nvalchemi.data.level_storage import SegmentedLevelStorage

        data_list = [
            AtomicData(
                atomic_numbers=torch.ones(2, dtype=torch.long),
                positions=torch.randn(2, 3),
                forces=torch.zeros(2, 3),
                energy=torch.zeros(1, 1),
            )
            for _ in range(3)
        ]
        batch = Batch.from_data_list(data_list)
        batch._storage.groups["edges"] = SegmentedLevelStorage(
            data={"dummy_edge_field": torch.zeros(6, 1)},
            segment_lengths=torch.tensor([2, 2, 2], dtype=torch.int32),
            device=batch.device,
            attr_map=batch._storage.attr_map,
            validate=False,
        )
        assert batch.num_nodes == batch.num_edges == 6

        group = BaseDynamics._infer_output_group(
            batch, "atomic_energies", torch.randn(6, 1)
        )
        assert group == "atoms"

    def test_first_unmapped_output_publish_is_fullgraph_compile_safe(self) -> None:
        # _infer_output_group branches on tensor values (torch.equal on
        # segment_lengths) whenever more than one group matches by total
        # length, which torch.compile(fullgraph=True) cannot trace. An
        # "edges" group whose per-graph counts match "atoms" forces that
        # branch; the first-ever allocation of an unmapped key must happen
        # during the eager priming step, before the compiled call ever
        # needs to resolve it.
        from nvalchemi.data.level_storage import SegmentedLevelStorage

        torch.compiler.reset()
        try:
            dynamics = _CompileNoOpDynamics(
                model=CompilerFriendlyExtraOutputModel(),
                convergence_hook=ConvergenceHook.from_fmax(1e6),
                device_type="cpu",
            )
            fused = FusedStage(
                sub_stages=[(0, dynamics)],
                compile_step=True,
                compile_kwargs={"backend": "eager", "fullgraph": True},
                device_type="cpu",
            )
            batch = create_batch_with_status(n_graphs=3)
            batch._storage.groups["edges"] = SegmentedLevelStorage(
                data={"dummy_edge_field": torch.zeros(batch.num_nodes, 1)},
                segment_lengths=torch.ones(batch.num_graphs, dtype=torch.int32),
                device=batch.device,
                attr_map=batch._storage.attr_map,
                validate=False,
            )

            fused.step(batch)

            assert batch._storage._group_name_from_attr("atomic_energies") == "atoms"
            assert torch.equal(batch.atomic_energies, batch.energy)
        finally:
            torch.compiler.reset()


class _GraduationRecorder:
    """Record every ON_GRADUATE mask handed to this hook."""

    stage = DynamicsStage.ON_GRADUATE
    frequency = 1

    def __init__(self) -> None:
        self.masks: list[list[bool]] = []

    def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:  # noqa: ARG002
        self.masks.append(ctx.graduated_mask.tolist())


class _MidStepGraduationHook:
    """Move graph 0 to *target* at *stage* on step 1, once priming has passed."""

    frequency = 1

    def __init__(self, stage: DynamicsStage, target: int) -> None:
        self.stage = stage
        self.target = target

    def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:  # noqa: ARG002
        if ctx.step_count == 1:
            ctx.batch.status.view(-1)[0] = self.target


class TestFusedStageOnGraduate:
    """ON_GRADUATE dispatch inside FusedStage, at both levels."""

    def test_a_criterion_graduation_is_reported_once_at_both_levels(self) -> None:
        """The step a graph converges out, sub-stage and fused hooks see it once."""
        dynamics = BaseDynamics(
            model=NonConservativeDemoModel(),
            convergence_hook=ConvergenceHook(
                criteria={"key": "energy_change", "threshold": 0.5}
            ),
        )
        sub_recorder = _GraduationRecorder()
        dynamics.register_hook(sub_recorder)
        fused = FusedStage(sub_stages=[(0, dynamics)])
        fused_recorder = _GraduationRecorder()
        fused.register_hook(fused_recorder)

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 0])
        batch.energy_change = torch.ones(2)
        fused.step(batch)
        batch.energy_change = torch.tensor([0.0, 1.0])
        fused.step(batch)
        fused.step(batch)

        expected = [[False, False], [True, False], [False, False]]
        assert sub_recorder.masks == expected
        assert fused_recorder.masks == expected
        assert batch.status.view(-1).tolist() == [fused.exit_status, 0]

    def test_a_step_budget_graduation_is_reported_on_its_own_step(self) -> None:
        """The budget migrates after AFTER_STEP, and ON_GRADUATE still sees it."""
        dynamics = BaseDynamics(model=NonConservativeDemoModel(), n_steps=2)
        fused = FusedStage(sub_stages=[(0, dynamics)])
        recorder = _GraduationRecorder()
        fused.register_hook(recorder)

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 0])
        for _ in range(3):
            fused.step(batch)

        assert recorder.masks == [[False, False], [True, True], [False, False]]

    @pytest.mark.parametrize(
        "stage",
        [DynamicsStage.AFTER_COMPUTE, DynamicsStage.AFTER_POST_UPDATE],
        ids=["after_compute", "after_post_update"],
    )
    def test_a_sub_stage_hook_graduation_before_after_step_is_reported_once(
        self, stage: DynamicsStage
    ) -> None:
        """A status change at an earlier boundary shows in that step's mask at both levels."""
        dynamics = BaseDynamics(model=NonConservativeDemoModel())
        fused = FusedStage(sub_stages=[(0, dynamics)])
        sub_recorder, fused_recorder = _GraduationRecorder(), _GraduationRecorder()
        dynamics.register_hook(_MidStepGraduationHook(stage, fused.exit_status))
        dynamics.register_hook(sub_recorder)
        fused.register_hook(fused_recorder)

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 0])
        for _ in range(3):
            fused.step(batch)

        expected = [[False, False], [True, False], [False, False]]
        assert sub_recorder.masks == expected
        assert fused_recorder.masks == expected
        assert batch.status.view(-1).tolist() == [fused.exit_status, 0]

    def test_a_sub_stage_sees_only_the_graphs_it_owned(self) -> None:
        """The sub-stage mask is restricted to the graphs it held at step start."""
        first = BaseDynamics(model=NonConservativeDemoModel(), n_steps=1)
        second = BaseDynamics(model=NonConservativeDemoModel(), n_steps=1)
        first_recorder, second_recorder = _GraduationRecorder(), _GraduationRecorder()
        first.register_hook(first_recorder)
        second.register_hook(second_recorder)
        fused = FusedStage(sub_stages=[(0, first), (1, second)])

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 1])
        fused.step(batch)

        assert first_recorder.masks == [[False, False]]
        assert second_recorder.masks == [[False, True]]

    def test_no_dispatch_without_a_listening_hook(self) -> None:
        """A fused stage without ON_GRADUATE hooks builds no such context."""
        dynamics = BaseDynamics(model=NonConservativeDemoModel(), n_steps=1)
        fused = FusedStage(sub_stages=[(0, dynamics)])
        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 0])
        with patch.object(fused, "_build_context", wraps=fused._build_context) as build:
            fused.step(batch)
        assert all(
            call.kwargs.get("graduated_mask") is None for call in build.call_args_list
        )


# -----------------------------------------------------------------------------
# TestFusedStageDeviceValidation
# -----------------------------------------------------------------------------


class TestFusedStageDeviceValidation:
    """Tests for FusedStage device_type consistency validation.

    A FusedStage runs all sub-stages on a single device with a shared
    batch and forward pass. Mixing device types is invalid and must
    raise ``ValueError`` at construction time.
    """

    def setup_method(self) -> None:
        """Set up test fixtures before each test method."""
        self.model = NonConservativeDemoModel()

    def test_same_device_type_allowed(self) -> None:
        """FusedStage should accept sub-stages with the same device_type."""
        dyn0 = BaseDynamics(model=self.model, device_type="cpu")
        dyn1 = BaseDynamics(model=self.model, device_type="cpu")

        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1)])
        assert fused.sub_stages[0][1].device_type == "cpu"
        assert fused.sub_stages[1][1].device_type == "cpu"

    def test_mixed_device_types_raises(self) -> None:
        """FusedStage should reject sub-stages with different device_types."""
        dyn_cpu = BaseDynamics(model=self.model, device_type="cpu")
        dyn_cuda = BaseDynamics(model=self.model, device_type="cuda")

        with pytest.raises(ValueError, match="same device_type"):
            FusedStage(sub_stages=[(0, dyn_cpu), (1, dyn_cuda)])

    def test_mixed_device_types_error_message_includes_details(self) -> None:
        """Error message should include per-stage device_type mapping."""
        dyn_cpu = BaseDynamics(model=self.model, device_type="cpu")
        dyn_cuda = BaseDynamics(model=self.model, device_type="cuda")

        with pytest.raises(ValueError, match=r"\{0: 'cpu', 1: 'cuda'\}"):
            FusedStage(sub_stages=[(0, dyn_cpu), (1, dyn_cuda)])

    def test_three_stages_same_device_type(self) -> None:
        """FusedStage with three sub-stages of same device_type should work."""
        dyn0 = BaseDynamics(model=self.model, device_type="cuda")
        dyn1 = BaseDynamics(model=self.model, device_type="cuda")
        dyn2 = BaseDynamics(model=self.model, device_type="cuda")

        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1), (2, dyn2)])
        assert len(fused.sub_stages) == 3

    def test_three_stages_one_different_raises(self) -> None:
        """FusedStage should reject if any one sub-stage has a different device_type."""
        dyn0 = BaseDynamics(model=self.model, device_type="cuda")
        dyn1 = BaseDynamics(model=self.model, device_type="cpu")
        dyn2 = BaseDynamics(model=self.model, device_type="cuda")

        with pytest.raises(ValueError, match="same device_type"):
            FusedStage(sub_stages=[(0, dyn0), (1, dyn1), (2, dyn2)])

    def test_plus_operator_mixed_device_types_raises(self) -> None:
        """dyn_a + dyn_b should raise if device_types differ."""
        dyn_cpu = BaseDynamics(model=self.model, device_type="cpu")
        dyn_cuda = BaseDynamics(model=self.model, device_type="cuda")

        with pytest.raises(ValueError, match="same device_type"):
            dyn_cpu + dyn_cuda

    def test_fused_add_mixed_device_types_raises(self) -> None:
        """fused + dyn should raise if the new dyn has a different device_type."""
        dyn0 = BaseDynamics(model=self.model, device_type="cpu")
        dyn1 = BaseDynamics(model=self.model, device_type="cpu")
        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1)])

        dyn_cuda = BaseDynamics(model=self.model, device_type="cuda")
        with pytest.raises(ValueError, match="same device_type"):
            fused + dyn_cuda

    def test_default_device_type_is_cuda(self) -> None:
        """BaseDynamics default device_type should be 'cuda'."""
        dyn = BaseDynamics(model=self.model)
        assert dyn.device_type == "cuda"


# -----------------------------------------------------------------------------
# TestCommunicationMixinStreamContext
# -----------------------------------------------------------------------------


class TestCommunicationMixinStreamContext:
    """Tests for _CommunicationMixin.__enter__ / __exit__ stream context."""

    @pytest.fixture(autouse=True)
    def _mock_warp(self):
        """Mock the warp stream API — real conversion rejects mocked streams."""
        with (
            patch("nvalchemi.dynamics.base.wp") as mock_wp,
            patch(
                "torch.cuda.current_stream",
                return_value=MagicMock(spec=torch.cuda.Stream),
            ) as mock_current_stream,
        ):
            mock_wp.stream_from_torch.return_value = MagicMock()
            mock_wp.ScopedStream.return_value = MagicMock()
            self.mock_wp = mock_wp
            self.mock_current_stream = mock_current_stream
            yield

    def setup_method(self) -> None:
        """Set up test fixtures before each test method."""
        self.model = DemoModelWrapper(DemoModel())

    def test_enter_creates_stream_on_cuda(self) -> None:
        """__enter__ creates a CUDA stream and enters a StreamContext on CUDA devices."""
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch(
                "torch.cuda.Stream", return_value=mock_stream
            ) as mock_stream_cls:
                with patch(
                    "torch.cuda.stream", return_value=mock_stream_ctx
                ) as mock_stream_fn:
                    # Create dynamics with device_type="cuda"
                    dyn = BaseDynamics(model=self.model, device_type="cuda")

                    # Mock device property to avoid actual CUDA device creation
                    with patch.object(
                        type(dyn), "device", property(lambda s: torch.device("cuda:0"))
                    ):
                        result = dyn.__enter__()

                        # Assert Stream was created with the device
                        mock_stream_cls.assert_called_once_with(
                            device=torch.device("cuda:0")
                        )

                        # The dedicated stream waits for work submitted before entry.
                        self.mock_current_stream.assert_called_once_with(
                            torch.device("cuda:0")
                        )
                        mock_stream.wait_stream.assert_called_once_with(
                            self.mock_current_stream.return_value
                        )

                        # Assert torch.cuda.stream() was called with the stream
                        mock_stream_fn.assert_called_once_with(mock_stream)

                        # Assert the context was entered
                        mock_stream_ctx.__enter__.assert_called_once()

                        # Assert both stream views are exposed
                        assert dyn.torch_stream is mock_stream
                        assert (
                            dyn.warp_stream
                            is self.mock_wp.stream_from_torch.return_value
                        )

                        # The joint context entered the torch side
                        assert dyn._stream_ctx is not None

                        # Assert returns self
                        assert result is dyn

    def test_enter_noop_on_cpu(self) -> None:
        """__enter__ is a no-op on CPU devices — _stream remains None."""
        dyn = BaseDynamics(model=self.model, device_type="cpu")

        # Verify initial state
        assert dyn._stream is None
        assert dyn._stream_ctx is None

        result = dyn.__enter__()

        # Stream should remain None on CPU
        assert dyn._stream is None
        assert dyn._stream_ctx is None

        # Should return self
        assert result is dyn

    def test_enter_and_exit_bind_warp_stream(self) -> None:
        """__enter__ converts the torch stream to warp and enters both; __exit__ clears."""
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    dyn = BaseDynamics(model=self.model, device_type="cuda")

                    with patch.object(
                        type(dyn), "device", property(lambda s: torch.device("cuda:0"))
                    ):
                        dyn.__enter__()

                        self.mock_wp.stream_from_torch.assert_called_once_with(
                            mock_stream
                        )
                        assert (
                            dyn.warp_stream
                            is self.mock_wp.stream_from_torch.return_value
                        )
                        wp_ctx = self.mock_wp.ScopedStream.return_value
                        wp_ctx.__enter__.assert_called_once()

                        dyn.__exit__(None, None, None)
                        assert wp_ctx.__exit__.call_count == 1
                        assert wp_ctx.__exit__.call_args.args[-3:] == (
                            None,
                            None,
                            None,
                        )
                        assert dyn.warp_stream is None

    def test_exit_clears_stream(self) -> None:
        """__exit__ exits the StreamContext and clears stream references."""
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    dyn = BaseDynamics(model=self.model, device_type="cuda")

                    with patch.object(
                        type(dyn), "device", property(lambda s: torch.device("cuda:0"))
                    ):
                        # Enter the context
                        dyn.__enter__()

                        # Verify stream is set
                        assert dyn.torch_stream is mock_stream
                        assert dyn._stream_ctx is not None

                        # Exit the context
                        dyn.__exit__(None, None, None)

                        # Assert __exit__ was called on the stream context
                        # (ExitStack invokes it via the type, so the mock
                        # records itself as the first argument).
                        assert mock_stream_ctx.__exit__.call_count == 1
                        assert mock_stream_ctx.__exit__.call_args.args[-3:] == (
                            None,
                            None,
                            None,
                        )

                        # Assert streams and context are cleared
                        assert dyn.torch_stream is None
                        assert dyn.warp_stream is None
                        assert dyn._stream_ctx is None

    def test_stream_property_returns_active_stream(self) -> None:
        """The stream property returns the active stream inside context, None outside."""
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    dyn = BaseDynamics(model=self.model, device_type="cuda")

                    with patch.object(
                        type(dyn), "device", property(lambda s: torch.device("cuda:0"))
                    ):
                        # Before __enter__, nothing is active
                        assert dyn.stream is None
                        assert dyn.torch_stream is None

                        # After __enter__, the joint context and streams exist
                        dyn.__enter__()
                        assert dyn.stream is dyn._stream_ctx
                        assert dyn.torch_stream is mock_stream

                        # After __exit__, everything clears again
                        dyn.__exit__(None, None, None)
                        assert dyn.stream is None
                        assert dyn.torch_stream is None

    def test_context_manager_protocol(self) -> None:
        """'with dynamics_instance:' works end-to-end."""
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    dyn = BaseDynamics(model=self.model, device_type="cuda")

                    with patch.object(
                        type(dyn), "device", property(lambda s: torch.device("cuda:0"))
                    ):
                        # Use the context manager protocol
                        with dyn:
                            # Inside the with block, streams should be active
                            assert dyn.torch_stream is mock_stream
                            assert dyn.stream is not None

                        # After exiting, everything should be cleared
                        assert dyn.stream is None
                        assert dyn.torch_stream is None

                        # Verify __enter__ and __exit__ were called on the stream context
                        mock_stream_ctx.__enter__.assert_called_once()
                        assert mock_stream_ctx.__exit__.call_count == 1


class TestFusedStageStreamContext:
    """Tests for FusedStage.__enter__ / __exit__ stream propagation to sub-stages."""

    @pytest.fixture(autouse=True)
    def _mock_warp(self):
        """Mock the warp stream API — real conversion rejects mocked streams."""
        with (
            patch("nvalchemi.dynamics.base.wp") as mock_wp,
            patch(
                "torch.cuda.current_stream",
                return_value=MagicMock(spec=torch.cuda.Stream),
            ),
        ):
            mock_wp.stream_from_torch.return_value = MagicMock()
            mock_wp.ScopedStream.return_value = MagicMock()
            self.mock_wp = mock_wp
            yield

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.model = NonConservativeDemoModel()

    def test_fused_enter_propagates_stream_to_substages(self) -> None:
        """__enter__ propagates the CUDA stream to all sub-stage dynamics."""
        # Create two dynamics and a FusedStage
        dyn0 = BaseDynamics(model=self.model, device_type="cuda")
        dyn1 = BaseDynamics(model=self.model, device_type="cuda")
        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1)])

        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    with patch.object(
                        type(fused),
                        "device",
                        property(lambda s: torch.device("cuda:0")),
                    ):
                        fused.__enter__()

                        # All sub-stages should have the same stream reference
                        assert dyn0._stream is mock_stream
                        assert dyn1._stream is mock_stream
                        # FusedStage itself should also have the stream
                        assert fused._stream is mock_stream

    def test_fused_exit_clears_substage_streams(self) -> None:
        """__exit__ clears _stream on all sub-stages."""
        dyn0 = BaseDynamics(model=self.model, device_type="cuda")
        dyn1 = BaseDynamics(model=self.model, device_type="cuda")
        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1)])

        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    with patch.object(
                        type(fused),
                        "device",
                        property(lambda s: torch.device("cuda:0")),
                    ):
                        fused.__enter__()
                        fused.__exit__(None, None, None)

                        # All sub-stage streams should be cleared
                        assert dyn0._stream is None
                        assert dyn1._stream is None
                        # FusedStage's own stream should be cleared too
                        assert fused._stream is None
                        assert fused._stream_ctx is None

    def test_fused_context_manager_end_to_end(self) -> None:
        """'with fused:' propagates and cleans up streams end-to-end."""
        dyn0 = BaseDynamics(model=self.model, device_type="cuda")
        dyn1 = BaseDynamics(model=self.model, device_type="cuda")
        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1)])

        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    with patch.object(
                        type(fused),
                        "device",
                        property(lambda s: torch.device("cuda:0")),
                    ):
                        with fused:
                            # Inside: all sub-stages share the stream
                            assert fused.torch_stream is mock_stream
                            assert dyn0._stream is mock_stream
                            assert dyn1._stream is mock_stream

                        # Outside: everything is cleaned up
                        assert fused.torch_stream is None
                        assert dyn0._stream is None
                        assert dyn1._stream is None

    def test_fused_cpu_noop(self) -> None:
        """On CPU devices, __enter__/__exit__ are no-ops for FusedStage and sub-stages."""
        dyn0 = BaseDynamics(model=self.model, device_type="cpu")
        dyn1 = BaseDynamics(model=self.model, device_type="cpu")
        fused = FusedStage(sub_stages=[(0, dyn0), (1, dyn1)], device_type="cpu")

        with fused:
            assert fused.stream is None
            assert dyn0._stream is None
            assert dyn1._stream is None

        assert fused.stream is None

    def test_fused_three_substages(self) -> None:
        """Stream propagation works with three sub-stages (via + operator)."""
        dyn0 = BaseDynamics(model=self.model, device_type="cuda")
        dyn1 = BaseDynamics(model=self.model, device_type="cuda")
        dyn2 = BaseDynamics(model=self.model, device_type="cuda")
        fused = dyn0 + dyn1 + dyn2

        mock_stream = MagicMock(spec=torch.cuda.Stream)
        mock_stream_ctx = MagicMock()

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.Stream", return_value=mock_stream):
                with patch("torch.cuda.stream", return_value=mock_stream_ctx):
                    with patch.object(
                        type(fused),
                        "device",
                        property(lambda s: torch.device("cuda:0")),
                    ):
                        with fused:
                            # All three sub-stage dynamics should share the stream
                            for _, dyn in fused.sub_stages:
                                assert dyn._stream is mock_stream

                        # All cleaned up
                        for _, dyn in fused.sub_stages:
                            assert dyn._stream is None


# -----------------------------------------------------------------------------
# TestDistributedPipelineComposition
# -----------------------------------------------------------------------------


class TestDistributedPipelineComposition:
    """Tests for multi-stage pipeline composition via the | operator."""

    def setup_method(self) -> None:
        """Set up test fixtures before each test method."""
        self.model = NonConservativeDemoModel()

    def test_three_stage_pipe_operator(self) -> None:
        """dyn1 | dyn2 | dyn3 produces a DistributedPipeline with 3 stages."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        pipeline = dyn1 | dyn2 | dyn3
        assert isinstance(pipeline, DistributedPipeline)
        assert len(pipeline.stages) == 3
        assert set(pipeline.stages.keys()) == {0, 1, 2}

    def test_four_stage_pipe_operator(self) -> None:
        """dyn1 | dyn2 | dyn3 | dyn4 produces 4 stages at ranks 0, 1, 2, 3."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        dyn4 = BaseDynamics(model=self.model)
        pipeline = dyn1 | dyn2 | dyn3 | dyn4
        assert isinstance(pipeline, DistributedPipeline)
        assert len(pipeline.stages) == 4
        assert set(pipeline.stages.keys()) == {0, 1, 2, 3}

    def test_pipe_preserves_stage_identity(self) -> None:
        """Each stages[rank] is the exact dynamics object passed in."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        pipeline = dyn1 | dyn2 | dyn3
        assert pipeline.stages[0] is dyn1
        assert pipeline.stages[1] is dyn2
        assert pipeline.stages[2] is dyn3

    def test_pipe_setup_wires_prior_next_ranks(self) -> None:
        """After setup(), prior_rank/next_rank chain is correctly wired."""
        cfg = BufferConfig(num_systems=10, num_nodes=100, num_edges=200)
        dyn1 = BaseDynamics(model=self.model, buffer_config=cfg)
        dyn2 = BaseDynamics(model=self.model, buffer_config=cfg)
        dyn3 = BaseDynamics(model=self.model, buffer_config=cfg)
        pipeline = dyn1 | dyn2 | dyn3
        pipeline.setup()
        assert pipeline.stages[0].prior_rank is None
        assert pipeline.stages[0].next_rank == 1
        assert pipeline.stages[1].prior_rank == 0
        assert pipeline.stages[1].next_rank == 2
        assert pipeline.stages[2].prior_rank == 1
        assert pipeline.stages[2].next_rank is None

    def test_plain_stage_n_steps_warns_during_setup(self) -> None:
        """A plain pipeline stage must not silently imply fixed-step graduation."""
        cfg = BufferConfig(num_systems=2, num_nodes=10, num_edges=0)
        first = BaseDynamics(
            model=self.model,
            n_steps=2,
            buffer_config=cfg,
            device_type="cpu",
        )
        second = BaseDynamics(
            model=self.model,
            buffer_config=cfg,
            device_type="cpu",
        )

        with pytest.warns(UserWarning, match="plain DistributedPipeline stage"):
            DistributedPipeline(stages={0: first, 1: second}).setup()

    def test_fused_in_multi_stage_pipeline(self) -> None:
        """(dyn1 + dyn2) | dyn3 | dyn4 works with FusedStage at rank 0."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        dyn4 = BaseDynamics(model=self.model)
        pipeline = (dyn1 + dyn2) | dyn3 | dyn4
        assert isinstance(pipeline, DistributedPipeline)
        assert len(pipeline.stages) == 3
        assert isinstance(pipeline.stages[0], FusedStage)
        assert pipeline.stages[1] is dyn3
        assert pipeline.stages[2] is dyn4

    def test_pipe_or_rejects_non_dynamics(self) -> None:
        """pipeline | 'not_a_dynamics' raises TypeError."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        pipeline = dyn1 | dyn2
        with pytest.raises(TypeError, match="Right operand of \\|"):
            pipeline | "not_a_dynamics"

    def test_pipe_operator_does_not_mutate_original(self) -> None:
        """pipeline | dyn3 returns a new pipeline; the original is unchanged."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        original = dyn1 | dyn2
        extended = original | dyn3
        assert len(original.stages) == 2
        assert len(extended.stages) == 3

    def test_two_stage_pipe_unchanged(self) -> None:
        """Basic backward compatibility: dyn1 | dyn2 still produces {0: dyn1, 1: dyn2}."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        pipeline = dyn1 | dyn2
        assert isinstance(pipeline, DistributedPipeline)
        assert len(pipeline.stages) == 2
        assert pipeline.stages[0] is dyn1
        assert pipeline.stages[1] is dyn2

    def test_pipeline_merge_two_pipelines(self) -> None:
        """(dyn1 | dyn2) | (dyn3 | dyn4) merges into a single 4-stage pipeline."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        dyn4 = BaseDynamics(model=self.model)
        left = dyn1 | dyn2
        right = dyn3 | dyn4
        merged = left | right
        assert isinstance(merged, DistributedPipeline)
        assert len(merged.stages) == 4
        assert set(merged.stages.keys()) == {0, 1, 2, 3}
        assert merged.stages[0] is dyn1
        assert merged.stages[1] is dyn2
        assert merged.stages[2] is dyn3
        assert merged.stages[3] is dyn4

    def test_pipeline_merge_setup_wires_correctly(self) -> None:
        """Merged pipelines have correct prior_rank/next_rank chain after setup()."""
        cfg = BufferConfig(num_systems=10, num_nodes=100, num_edges=200)
        dyn1 = BaseDynamics(model=self.model, buffer_config=cfg)
        dyn2 = BaseDynamics(model=self.model, buffer_config=cfg)
        dyn3 = BaseDynamics(model=self.model, buffer_config=cfg)
        dyn4 = BaseDynamics(model=self.model, buffer_config=cfg)
        left = dyn1 | dyn2
        right = dyn3 | dyn4
        merged = left | right
        merged.setup()
        # Verify linear chain: 0 -> 1 -> 2 -> 3
        assert merged.stages[0].prior_rank is None
        assert merged.stages[0].next_rank == 1
        assert merged.stages[1].prior_rank == 0
        assert merged.stages[1].next_rank == 2
        assert merged.stages[2].prior_rank == 1
        assert merged.stages[2].next_rank == 3
        assert merged.stages[3].prior_rank == 2
        assert merged.stages[3].next_rank is None

    def test_pipe_rejects_composition_after_dist_init(self) -> None:
        """pipeline | dyn raises RuntimeError when dist is already initialized."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        pipeline = dyn1 | dyn2
        with patch("nvalchemi.dynamics.base.dist.is_initialized", return_value=True):
            with pytest.raises(RuntimeError, match="Cannot compose pipelines"):
                pipeline | dyn3

    def test_pipe_merge_rejects_after_dist_init(self) -> None:
        """pipeline1 | pipeline2 raises RuntimeError when dist is initialized."""
        dyn1 = BaseDynamics(model=self.model)
        dyn2 = BaseDynamics(model=self.model)
        dyn3 = BaseDynamics(model=self.model)
        dyn4 = BaseDynamics(model=self.model)
        pipeline1 = dyn1 | dyn2
        pipeline2 = dyn3 | dyn4
        with patch("nvalchemi.dynamics.base.dist.is_initialized", return_value=True):
            with pytest.raises(RuntimeError, match="Cannot compose pipelines"):
                pipeline1 | pipeline2


# -----------------------------------------------------------------------------
# Helper class for FusedStage substage hook tests
# -----------------------------------------------------------------------------


class _TrackingHook:
    """Minimal hook that records every call for testing."""

    def __init__(self, stage: DynamicsStage, frequency: int = 1) -> None:
        self.stage = stage
        self.frequency = frequency
        self.call_count = 0
        self.call_step_counts: list[int] = []
        self.converged_masks: list[torch.Tensor | None] = []
        self.active_masks: list[torch.Tensor | None] = []
        self.contexts: list[DynamicsContext] = []

    def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:
        """Record the call, step count, and context masks."""
        self.call_count += 1
        self.contexts.append(ctx)
        if stage != DynamicsStage.ON_ADMISSION:
            assert ctx.previous_graph_indices is None
        self.call_step_counts.append(ctx.step_count)
        self.converged_masks.append(ctx.converged_mask)
        self.active_masks.append(
            None if ctx.active_graph_mask is None else ctx.active_graph_mask.clone()
        )


class _OrderedHook:
    """Minimal hook that records its label and active graph mask."""

    def __init__(
        self,
        stage: DynamicsStage,
        label: str,
        calls: list[str],
    ) -> None:
        self.stage = stage
        self.frequency = 1
        self.label = label
        self.calls = calls
        self.active_masks: list[torch.Tensor] = []

    def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:
        """Record this hook's label and active graph mask."""
        assert ctx.active_graph_mask is not None
        self.calls.append(self.label)
        self.active_masks.append(ctx.active_graph_mask.clone())


# -----------------------------------------------------------------------------
# TestFusedStageSubstageHooks
# -----------------------------------------------------------------------------


class TestFusedStageSubstageHooks:
    """Tests for FusedStage substage hook firing.

    Verifies that hooks registered on substages fire correctly during
    FusedStage.step(), including:
    - All nine non-convergence lifecycle stages on sub-stages
    - All non-convergence lifecycle stages on FusedStage
    - ON_CONVERGE (when convergence is detected)
    - Hook frequency is respected
    - Correct firing order
    - Step counts are incremented on substages
    """

    def setup_method(self) -> None:
        """Set up test fixtures before each test method.

        Uses NonConservativeDemoModel because tests that call compute() followed
        by masked_update() fail with conservative models (compute enables grads
        on positions, which then conflicts with masked_update's in-place ops).
        """
        self.model = NonConservativeDemoModel()

    @pytest.mark.parametrize(
        "stage",
        [
            DynamicsStage.BEFORE_STEP,
            DynamicsStage.BEFORE_PRE_UPDATE,
            DynamicsStage.AFTER_PRE_UPDATE,
            DynamicsStage.BEFORE_COMPUTE,
            DynamicsStage.AFTER_COMPUTE,
            DynamicsStage.BEFORE_POST_UPDATE,
            DynamicsStage.AFTER_POST_UPDATE,
            DynamicsStage.AFTER_STEP,
        ],
    )
    def test_fused_hooks_bracket_substage_hooks(self, stage: DynamicsStage) -> None:
        """Fused hooks should wrap sub-stage hooks at every shared boundary."""
        events: list[str] = []

        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        fused.register_hook(_OrderedHook(stage, "fused", events))
        dynamics0.register_hook(_OrderedHook(stage, "substage0", events))
        dynamics1.register_hook(_OrderedHook(stage, "substage1", events))

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 1])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused._forces_primed = True
        fused.step(batch)

        if stage.name.startswith("BEFORE_"):
            expected = ["fused", "substage0", "substage1"]
        else:
            expected = ["substage0", "substage1", "fused"]
        assert events == expected

    def test_force_priming_brackets_compute_hooks_before_first_step(self) -> None:
        """Initial force priming runs the nested compute-hook lifecycle once."""
        events: list[str] = []

        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        fused_before = _OrderedHook(
            DynamicsStage.BEFORE_COMPUTE, "fused-before-compute", events
        )
        substage0_before = _OrderedHook(
            DynamicsStage.BEFORE_COMPUTE, "substage0-before-compute", events
        )
        substage1_before = _OrderedHook(
            DynamicsStage.BEFORE_COMPUTE, "substage1-before-compute", events
        )
        substage0_after = _OrderedHook(
            DynamicsStage.AFTER_COMPUTE, "substage0-after-compute", events
        )
        substage1_after = _OrderedHook(
            DynamicsStage.AFTER_COMPUTE, "substage1-after-compute", events
        )
        fused_after = _OrderedHook(
            DynamicsStage.AFTER_COMPUTE, "fused-after-compute", events
        )

        fused.register_hook(fused_before)
        dynamics0.register_hook(substage0_before)
        dynamics1.register_hook(substage1_before)
        dynamics0.register_hook(substage0_after)
        dynamics1.register_hook(substage1_after)
        fused.register_hook(fused_after)
        fused.register_hook(
            _OrderedHook(DynamicsStage.BEFORE_STEP, "before-step", events)
        )

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 1, fused.exit_status])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        original_compute = fused.compute

        def recording_compute(
            batch: Batch,
            active_graph_mask: torch.Tensor | None = None,
        ) -> Any:
            events.append("compute")
            return original_compute(batch, active_graph_mask)

        with patch.object(
            fused, "compute", side_effect=recording_compute
        ) as compute_spy:
            fused.step(batch)

        compute_events = [
            "fused-before-compute",
            "substage0-before-compute",
            "substage1-before-compute",
            "compute",
            "substage0-after-compute",
            "substage1-after-compute",
            "fused-after-compute",
        ]
        assert events == compute_events + ["before-step"] + compute_events
        assert compute_spy.call_count == 2

        for hook in (fused_before, fused_after):
            assert hook.active_masks[0].tolist() == [True, True, False]
        for hook in (substage0_before, substage0_after):
            assert hook.active_masks[0].tolist() == [True, False, False]
        for hook in (substage1_before, substage1_after):
            assert hook.active_masks[0].tolist() == [False, True, False]

    def test_shared_compute_preserves_graduated_model_outputs(self) -> None:
        """Fused shared forwards do not publish into globally inactive rows."""
        model = CompilerFriendlyModel()
        dynamics0 = _CompileNoOpDynamics(model=model)
        dynamics1 = _CompileNoOpDynamics(model=model)
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 1, fused.exit_status])
        batch.forces[2].fill_(-13.0)
        batch.energy[2].fill_(-11.0)

        fused.step(batch)

        torch.testing.assert_close(batch.forces[2], torch.full((3,), -13.0))
        torch.testing.assert_close(batch.energy[2], torch.full((1,), -11.0))
        assert not torch.equal(batch.forces[0], torch.full((3,), -13.0))
        assert not torch.equal(batch.forces[1], torch.full((3,), -13.0))

    def test_admission_hooks_ignore_frequency_across_runs(self) -> None:
        """Admission hooks refire across runs with stage-specific masks."""
        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])
        hooks = [
            _TrackingHook(DynamicsStage.ON_ADMISSION, frequency=2) for _ in range(3)
        ]
        fused.register_hook(hooks[0])
        dynamics0.register_hook(hooks[1])
        dynamics1.register_hook(hooks[2])

        batch = create_batch_with_status(n_graphs=2)
        batch.status = torch.tensor([0, 1])

        fused.run(batch, n_steps=1)
        fused._record_batch_change(batch, torch.arange(batch.num_graphs))
        dynamics0._record_batch_change(batch, torch.arange(batch.num_graphs))
        fused.run(batch, n_steps=1)

        for index in range(2):
            indices = hooks[0].contexts[index].previous_graph_indices
            assert indices.tolist() == [-1, -1]
            assert hooks[1].contexts[index].previous_graph_indices is indices
            assert hooks[2].contexts[index].previous_graph_indices is indices
        # Status migration changes ownership, not batch membership.
        batch.status[:] = 1
        fused.step(batch)
        assert [hook.call_count for hook in hooks] == [2, 2, 2]

        assert hooks[0].call_step_counts == [0, 1]
        assert hooks[0].active_masks[0].tolist() == [True, True]
        assert hooks[0].active_masks[1].tolist() == [True, True]

        assert hooks[1].call_step_counts == [0, 1]
        assert hooks[1].active_masks[0].tolist() == [True, False]
        assert hooks[1].active_masks[1].tolist() == [True, False]

        assert hooks[2].call_step_counts == [0, 1]
        assert hooks[2].active_masks[0].tolist() == [False, True]
        assert hooks[2].active_masks[1].tolist() == [False, True]

    def test_fused_hook_registration_warnings(self) -> None:
        """Deprecated and sub-stage-only registrations warn clearly."""
        fused = FusedStage(sub_stages=[(0, BaseDynamics(model=self.model))])
        deprecated_hook = _TrackingHook(DynamicsStage.AFTER_STEP)
        converge_hook = _TrackingHook(DynamicsStage.ON_CONVERGE)

        with pytest.warns(DeprecationWarning, match="register_fused_hook"):
            fused.register_fused_hook(deprecated_hook)
        with pytest.warns(UserWarning, match="sub-stage-only.*ON_CONVERGE"):
            fused.register_hook(converge_hook)

        assert deprecated_hook in fused.hooks
        assert converge_hook in fused.hooks

    @pytest.mark.parametrize(
        "stage",
        [
            DynamicsStage.BEFORE_PRE_UPDATE,
            DynamicsStage.AFTER_PRE_UPDATE,
            DynamicsStage.BEFORE_POST_UPDATE,
            DynamicsStage.AFTER_POST_UPDATE,
        ],
    )
    def test_fused_update_hooks_receive_overall_update_mask(
        self, stage: DynamicsStage
    ) -> None:
        """Fused update hooks receive one mask spanning update-eligible graphs."""

        class _MaskCapture:
            frequency = 1

            def __init__(self) -> None:
                self.stage = stage
                self.masks: list[torch.Tensor] = []

            def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:
                self.masks.append(ctx.active_graph_mask.clone())

        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])
        hook = _MaskCapture()
        fused.register_hook(hook)

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 1, fused.exit_status])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused.step(batch)

        assert len(hook.masks) == 1
        assert hook.masks[0].tolist() == [True, True, False]

    @pytest.mark.parametrize(
        "stage",
        [
            DynamicsStage.BEFORE_PRE_UPDATE,
            DynamicsStage.AFTER_PRE_UPDATE,
            DynamicsStage.BEFORE_POST_UPDATE,
            DynamicsStage.AFTER_POST_UPDATE,
        ],
    )
    def test_fused_update_hooks_exclude_reprime_pending_graphs(
        self, stage: DynamicsStage
    ) -> None:
        """Fused update hooks exclude graphs sitting out for force repriming."""
        events: list[str] = []
        dynamics0 = BaseDynamics(model=self.model, n_steps=1)
        dynamics1 = BaseDynamics(model=self.model, reprime_on_entry=True)
        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])
        update_hook = _OrderedHook(stage, "update", events)
        compute_hook = _OrderedHook(DynamicsStage.AFTER_COMPUTE, "compute", events)
        fused.register_hook(update_hook)
        fused.register_hook(compute_hook)

        batch = create_batch_with_status(n_graphs=1)
        batch.status = torch.tensor([0])

        fused.step(batch)

        assert batch.status.item() == 1
        assert batch.reprime_pending.item()
        assert update_hook.active_masks[-1].tolist() == [True]

        fused.step(batch)

        assert update_hook.active_masks[-1].tolist() == [False]
        assert compute_hook.active_masks[-1].tolist() == [True]

    def test_substage_after_step_hooks_fire(self) -> None:
        """AFTER_STEP hooks on each substage should fire once per step.

        Creates two substages with AFTER_STEP hooks, steps once, and
        verifies both hooks fired exactly once.
        """
        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)

        hook0 = _TrackingHook(DynamicsStage.AFTER_STEP)
        hook1 = _TrackingHook(DynamicsStage.AFTER_STEP)
        dynamics0.register_hook(hook0)
        dynamics1.register_hook(hook1)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 1])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused.step(batch)

        assert hook0.call_count == 1
        assert hook1.call_count == 1

    def test_substage_before_step_hooks_fire(self) -> None:
        """BEFORE_STEP hooks on substages should fire at the start of each step.

        Registers a BEFORE_STEP hook on a substage, steps once, and
        verifies the hook fired once.
        """
        dynamics0 = BaseDynamics(model=self.model)

        hook = _TrackingHook(DynamicsStage.BEFORE_STEP)
        dynamics0.register_hook(hook)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused.step(batch)

        assert hook.call_count == 1

    def test_substage_after_compute_hooks_fire(self) -> None:
        """AFTER_COMPUTE hooks on substages should fire after the shared forward pass.

        Registers an AFTER_COMPUTE hook on a substage, steps once, and
        verifies the hook fired once.
        """
        dynamics0 = BaseDynamics(model=self.model)

        hook = _TrackingHook(DynamicsStage.AFTER_COMPUTE)
        dynamics0.register_hook(hook)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused._forces_primed = True
        fused.step(batch)

        assert hook.call_count == 1

    def test_substage_before_pre_update_and_after_post_update_hooks_fire(self) -> None:
        """BEFORE_PRE_UPDATE and AFTER_POST_UPDATE hooks bracket each substage's masked_update.

        Registers both hooks on a substage, steps once, and verifies
        both hooks fired once.
        """
        dynamics0 = BaseDynamics(model=self.model)

        hook_before = _TrackingHook(DynamicsStage.BEFORE_PRE_UPDATE)
        hook_after = _TrackingHook(DynamicsStage.AFTER_POST_UPDATE)
        dynamics0.register_hook(hook_before)
        dynamics0.register_hook(hook_after)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused.step(batch)

        assert hook_before.call_count == 1
        assert hook_after.call_count == 1

    def test_substage_on_converge_hooks_fire(self) -> None:
        """ON_CONVERGE hooks on substages should fire when convergence is detected.

        Creates a substage with a high convergence threshold so DemoModel
        forces always trigger convergence, registers an ON_CONVERGE hook,
        and verifies it fired.
        """
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )

        hook = _TrackingHook(DynamicsStage.ON_CONVERGE)
        dynamics0.register_hook(hook)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        fused.step(batch)

        assert hook.call_count == 1

    def test_substage_on_converge_mask_all_false_when_not_converged(self) -> None:
        """ON_CONVERGE hooks fire unconditionally but see an all-False mask.

        Gating the dispatch on ``converged.any()`` would be a per-step host
        sync inside the compiled step, so registered ON_CONVERGE hooks are
        always called and must consult ``ctx.converged_mask``. With a
        threshold of 0 the DemoModel forces never converge, so the mask
        must be all-False.
        """
        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(0.0),
        )

        hook = _TrackingHook(DynamicsStage.ON_CONVERGE)
        dynamics0.register_hook(hook)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])

        fused.step(batch)

        assert hook.call_count == 1
        assert hook.converged_masks[-1] is not None
        assert not hook.converged_masks[-1].any()

    def test_on_converge_only_fires_for_active_samples(self) -> None:
        """ON_CONVERGE converged_mask should only include samples active in that stage.

        Two-stage FusedStage where both stages use high-threshold convergence.
        Samples [0,1] are at status 0, sample [2] at status 1.
        Stage-0's ON_CONVERGE mask must be [True, True, False],
        stage-1's ON_CONVERGE mask must be [False, False, True].
        """

        class _MaskCapture:
            stage = DynamicsStage.ON_CONVERGE
            frequency = 1

            def __init__(self) -> None:
                self.masks: list[torch.Tensor] = []

            def __call__(self, ctx: DynamicsContext, stage: DynamicsStage) -> None:
                self.masks.append(ctx.converged_mask.clone())

        dynamics0 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )
        dynamics1 = BaseDynamics(
            model=self.model,
            convergence_hook=ConvergenceHook.from_fmax(1e6),
        )

        cap0 = _MaskCapture()
        cap1 = _MaskCapture()
        dynamics0.register_hook(cap0)
        dynamics1.register_hook(cap1)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 1])

        fused.step(batch)

        assert len(cap0.masks) == 1
        assert cap0.masks[0].tolist() == [True, True, False]
        assert len(cap1.masks) == 1
        assert cap1.masks[0].tolist() == [False, False, True]

    def test_substage_split_update_hooks_fire(self) -> None:
        """Split-update hooks fire around the shared model computation.

        All split lifecycle hooks fire at their corresponding
        substage boundaries.
        """
        dynamics0 = BaseDynamics(model=self.model)

        hook_before_compute = _TrackingHook(DynamicsStage.BEFORE_COMPUTE)
        hook_after_pre = _TrackingHook(DynamicsStage.AFTER_PRE_UPDATE)
        hook_before_post = _TrackingHook(DynamicsStage.BEFORE_POST_UPDATE)
        dynamics0.register_hook(hook_before_compute)
        dynamics0.register_hook(hook_after_pre)
        dynamics0.register_hook(hook_before_post)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused._forces_primed = True
        fused.step(batch)

        assert hook_before_compute.call_count == 1
        assert hook_after_pre.call_count == 1
        assert hook_before_post.call_count == 1

    def test_substage_step_count_incremented(self) -> None:
        """Substages and FusedStage should have step_count incremented together.

        Creates a FusedStage with two substages, steps 3 times, and
        verifies each substage's step_count == 3 and FusedStage's step_count == 3.
        """
        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 1])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        for _ in range(3):
            fused.step(batch)

        assert dynamics0.step_count == 3
        assert dynamics1.step_count == 3
        assert fused.step_count == 3

    def test_substage_hook_frequency_respected(self) -> None:
        """Substage hooks should respect their frequency setting.

        Registers an AFTER_STEP hook with frequency=3 on a substage,
        steps the FusedStage 6 times, and verifies the hook fired exactly
        2 times (at step_count 0 and 3).
        """
        dynamics0 = BaseDynamics(model=self.model)

        hook = _TrackingHook(DynamicsStage.AFTER_STEP, frequency=3)
        dynamics0.register_hook(hook)

        fused = FusedStage(sub_stages=[(0, dynamics0)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([0, 0, 0])
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        for _ in range(6):
            fused.step(batch)

        # Hooks fire when step_count % frequency == 0
        # step_count increments AFTER hooks fire, so:
        # - Step 0: step_count=0 before increment, 0 % 3 == 0 -> fires
        # - Step 1: step_count=1 before increment, 1 % 3 != 0 -> no fire
        # - Step 2: step_count=2 before increment, 2 % 3 != 0 -> no fire
        # - Step 3: step_count=3 before increment, 3 % 3 == 0 -> fires
        # - Step 4: step_count=4 before increment, 4 % 3 != 0 -> no fire
        # - Step 5: step_count=5 before increment, 5 % 3 != 0 -> no fire
        assert hook.call_count == 2
        assert hook.call_step_counts == [0, 3]

    def test_hooks_fire_on_substage_with_empty_mask(self) -> None:
        """Hooks should fire even when a substage's mask is empty.

        Creates a FusedStage with 2 substages, sets all batch.status = 1
        (so substage 0 has empty mask), registers BEFORE_PRE_UPDATE and
        AFTER_POST_UPDATE hooks on substage 0, and verifies they still fire.
        """
        dynamics0 = BaseDynamics(model=self.model)
        dynamics1 = BaseDynamics(model=self.model)

        hook_before = _TrackingHook(DynamicsStage.BEFORE_PRE_UPDATE)
        hook_after = _TrackingHook(DynamicsStage.AFTER_POST_UPDATE)
        dynamics0.register_hook(hook_before)
        dynamics0.register_hook(hook_after)

        fused = FusedStage(sub_stages=[(0, dynamics0), (1, dynamics1)])

        batch = create_batch_with_status(n_graphs=3)
        batch.status = torch.tensor([1, 1, 1])  # No samples for substage 0
        batch.fmax = torch.tensor([0.1, 0.1, 0.1])

        fused.step(batch)

        # Hooks should still fire, even though no samples have status=0
        assert hook_before.call_count == 1
        assert hook_after.call_count == 1
