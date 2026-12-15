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

"""UMA (fairchem-core) model wrapper.

Wraps a fairchem ``MLIPPredictUnit`` as a
:class:`~nvalchemi.models.base.BaseModelMixin`-compatible model.

UMA is multi-task — a single backbone checkpoint (``uma-s-1p1``,
``uma-s-1p2``, ``uma-m-1p1``) ships with heads for OMol25 (molecules),
OMat24 (crystals), OC20 (catalysis), ODAC23 (direct air capture), and
OMC (molecular crystals). Task selection happens at checkpoint load
time via ``task_name=`` and is baked into the wrapper — matching the
"one wrapper, one model" pattern used by :class:`~nvalchemi.models.mace.MACEWrapper`.

Usage
-----
::

    from nvalchemi.models.uma import UMAWrapper

    # OMol potential
    mol_wrapper = UMAWrapper.from_checkpoint(
        "uma-s-1p1", task_name="omol", device="cuda"
    )

    # OMat bulk-crystal potential (same checkpoint, different head)
    mat_wrapper = UMAWrapper.from_checkpoint(
        "uma-s-1p1", task_name="omat", device="cuda"
    )

Notes
-----
* Energy is the primitive differentiable output; forces and (for
  all UMA tasks) stress are derived via autograd. OMol stress is requested
  automatically when its checkpoint is loaded.
* OMol requires a total-charge field; the wrapper reads ``charge`` off
  the input ``AtomicData`` / ``Batch`` and defaults to 0 if absent.
  Spin multiplicity (``spin`` on the batch) defaults to 1 for OMol and
  0 for all other tasks.
* ``active_outputs`` defaults to ``{"energy", "forces", "stress"}`` for
  every task. Cell-less OMol inputs omit stress; otherwise stress has shape
  ``[B, 3, 3]`` in FairChem's configured base precision.

``torch.compile``
-----------------
Unlike :class:`~nvalchemi.models.mace.MACEWrapper` /
:class:`~nvalchemi.models.aimnet2.AIMNet2Wrapper`, the UMA wrapper does
**not** expose a ``compile_model`` flag. fairchem owns compilation
internally: it is a field on ``fairchem.core.units.mlip_unit.api.inference.InferenceSettings``
(``compile: bool``), not a ``torch.compile(model)`` call. Reach it
through :meth:`from_checkpoint`'s ``inference_settings`` argument:

* ``inference_settings="default"`` — fairchem 2.22's compiled, merged-MoLE
  FP32 preset for fixed-composition inference.
* ``inference_settings="batch"`` — eager, unmerged inference for changing
  batch composition.
* ``inference_settings="turbo"`` — the compiled, merged preset with TF32
  enabled for more speed at slightly lower precision.
* For reproducible controls, pass an ``InferenceSettings`` instance::

      from fairchem.core.units.mlip_unit.api.inference import (
          InferenceSettings,
      )

      wrapper = UMAWrapper.from_checkpoint(
          "uma-s-1p1",
          task_name="omat",
          device="cuda",
          inference_settings=InferenceSettings(
              compile=False,
              merge_mole=False,
              tf32=False,
              activation_checkpointing=False,
              execution_mode="general",
          ),
      )

Mixture-of-linear-experts (MoLE) layers
---------------------------------------
UMA mixes per-system expert weights in its SO(2) convolutions. With
``merge_mole=False`` (required whenever composition changes, e.g. SGC Monte
Carlo, or when systems of different composition share a batch) fairchem runs
those layers either as a pure-PyTorch loop over systems (``MOLE``) or through
the ``fairchem_cpp`` ``segment_mm`` CUDA extension (``MOLEDGL``, fairchem's
``moe_layer_type="dgl"``). :meth:`UMAWrapper.from_checkpoint` selects the
extension automatically when it is installed (``moe_layer_type="auto"``),
except with ``merge_mole=True`` or ``activation_checkpointing=True``, where
fairchem's ``MOLEDGL`` does not work and the loop is always used; on
an A100 it made 500-atom energy calls 1.6-2.0x faster and an SGC-NPT hybrid
1.3x (one walker) to 1.5x (four walkers) faster, for ~15% more GPU memory.
``fairchem_cpp`` is not on PyPI; see the user guide's UMA section for the
build.
"""

from __future__ import annotations

import contextlib
import copy
import os
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import torch
from torch import nn

from nvalchemi._optional import OptionalDependency
from nvalchemi._typing import ModelOutputs
from nvalchemi.data import AtomicData, Batch
from nvalchemi.distributed._core.context import current_dd_context
from nvalchemi.distributed._core.enums import Scope
from nvalchemi.distributed.compile_bridge import force_compile_static
from nvalchemi.distributed.helpers import (
    distributed_method,
    refresh_neighbors,
    scatter_to_owners,
    system_sum,
)
from nvalchemi.models.base import (
    BaseModelMixin,
    ModelConfig,
    NeighborConfig,
    NeighborListFormat,
)

if TYPE_CHECKING:
    from fairchem.core.units.mlip_unit import MLIPPredictUnit
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

__all__ = ["MoLELayerType", "UMATask", "UMAWrapper"]


# UMA task heads. The ``Literal`` is the single source of truth for valid task
# names; the membership set is derived from it.
UMATask = Literal["omol", "omat", "oc20", "odac", "omc"]
#: MoLE layer implementation of an unmerged UMA backbone (see
#: ``UMAWrapper.from_checkpoint``): fairchem's ``"pytorch"`` loop or the
#: ``fairchem_cpp`` segment_mm extension, which fairchem names ``"dgl"``.
MoLELayerType = Literal["auto", "pytorch", "dgl"]
_UMA_TASKS: frozenset[str] = frozenset(get_args(UMATask))

_FAIRCHEM_CPP_BUILD_HINT = (
    "fairchem_cpp is not on PyPI: build it from the fairchem_cpp branch of "
    "facebookresearch/fairchem (src/fairchem/fairchem_cpp, `pip install "
    "--no-build-isolation -e .` on a GPU node with nvcc matching torch's CUDA). "
    "`uv sync` removes it, so rebuild after every sync."
)


def _fairchem_cpp_available() -> bool:
    """Whether ``fairchem_cpp`` imported where fairchem's ``MOLEDGL`` will call it.

    Reads ``fairchem.core.models.uma.nn.mole.fairchem_cpp_found``, set by a real
    ``import fairchem_cpp``. The same-named flag in ``mole_utils`` is set to True
    without importing anything (fairchem 2.22-2.24), so it is True everywhere
    and fairchem's own "dgl" guard never fires.
    """
    try:
        from fairchem.core.models.uma.nn import mole  # noqa: PLC0415
    except ImportError:
        return False
    return bool(getattr(mole, "fairchem_cpp_found", False))


def _merge_compile_checkpointing(
    settings: Any,
) -> tuple[bool | None, bool | None, bool | None]:
    """``(merge_mole, compile, activation_checkpointing)`` of resolved inference
    settings; ``None`` where unknown."""
    if isinstance(settings, str):
        try:
            from fairchem.core.units.mlip_unit.api import (  # noqa: PLC0415
                inference,
            )
        except ImportError:
            return None, None, None
        # Preset name -> fairchem's inference_settings_<name>() factory.
        factory = getattr(inference, f"inference_settings_{settings}", None)
        if factory is None:
            return None, None, None
        settings = factory()
    return (
        getattr(settings, "merge_mole", None),
        getattr(settings, "compile", None),
        getattr(settings, "activation_checkpointing", None),
    )


def _resolve_moe_layer_type(
    requested: str, inference_settings: Any, is_uma_name: bool
) -> str:
    """Pick fairchem's ``moe_layer_type`` (``"pytorch"`` or ``"dgl"``) for one load.

    ``"auto"`` defers to ``NVALCHEMI_UMA_MOE_LAYER_TYPE`` (default ``"auto"``)
    and then applies ``"dgl"`` only where it is known to work: a registered
    ``uma-*`` checkpoint, ``merge_mole=False``, ``compile=False``,
    ``activation_checkpointing=False``. Merged and checkpointed settings use the
    loop even when ``"dgl"`` is requested explicitly (with a warning): fairchem's
    merge step reads ``MOLE.merged_linear_layer``, which ``MOLEDGL`` lacks, and
    checkpointing splits the edges into 131,072-edge chunks, past the first of
    which ``MOLEDGL``'s ``segment_mm`` raises "Segment index out of bound"
    (fairchem 2.22). Inside that
    scope a missing ``fairchem_cpp`` is a warning under ``"auto"`` and an error
    when ``"dgl"`` was asked for (argument or environment variable), so a
    production job that requires the extension cannot silently run slower.

    Raises
    ------
    ValueError
        On a value outside :data:`MoLELayerType`.
    ImportError
        When ``"dgl"`` is required but ``fairchem_cpp`` is not importable.
    """
    choices = get_args(MoLELayerType)
    if requested not in choices:
        raise ValueError(f"moe_layer_type {requested!r} must be one of {choices}")
    scoped = requested == "auto"
    mode = requested
    if scoped:
        mode = os.environ.get("NVALCHEMI_UMA_MOE_LAYER_TYPE", "auto").strip().lower()
        if mode not in choices:
            raise ValueError(
                f"NVALCHEMI_UMA_MOE_LAYER_TYPE={mode!r} must be one of {choices}"
            )
    if mode == "pytorch":
        return "pytorch"
    merge_mole, compile_on, checkpointing = _merge_compile_checkpointing(
        inference_settings
    )
    if merge_mole:
        # Merging folds the experts into plain linears: no MoLE layer runs, and
        # fairchem's merge step cannot fold MOLEDGL (no merged_linear_layer).
        if not scoped:
            warnings.warn(
                "moe_layer_type='dgl' has no effect with merge_mole=True "
                "(fairchem cannot merge MOLEDGL layers): using the pytorch loop",
                UserWarning,
                stacklevel=3,
            )
        return "pytorch"
    if checkpointing:
        # Activation checkpointing chunks the edges (131,072 per chunk); MOLEDGL
        # fails on every chunk after the first, i.e. on any large system.
        if not scoped:
            warnings.warn(
                "moe_layer_type='dgl' is not supported with activation_checkpointing=True "
                "(fairchem_cpp segment_mm fails past the first 131,072-edge chunk): "
                "using the pytorch loop",
                UserWarning,
                stacklevel=3,
            )
        return "pytorch"
    if scoped and (merge_mole is None or compile_on or not is_uma_name):
        return "pytorch"
    if not _fairchem_cpp_available():
        if mode == "dgl":
            raise ImportError(
                f"moe_layer_type 'dgl' requires fairchem_cpp. {_FAIRCHEM_CPP_BUILD_HINT}"
            )
        warnings.warn(
            "fairchem_cpp not found: unmerged UMA MoLE layers use fairchem's "
            "pure-PyTorch loop (~1.3-2x slower MC-MD on GPU). "
            + _FAIRCHEM_CPP_BUILD_HINT,
            UserWarning,
            stacklevel=3,
        )
        return "pytorch"
    if compile_on:
        warnings.warn(
            "moe_layer_type='dgl' with compile=True is untested: fairchem_cpp "
            "registers segment_mm without a fake-tensor kernel, so dynamo may "
            "graph-break at every MoLE layer",
            UserWarning,
            stacklevel=3,
        )
    return "dgl"


def _mole_layer_counts(predict_unit: Any) -> dict[str, int]:
    """Count fairchem MoLE layers by class (``MOLE`` / ``MOLEDGL``) in a predict unit."""
    model = getattr(predict_unit, "model", None)
    if not isinstance(model, nn.Module):
        return {}
    counts: dict[str, int] = {}
    for module in model.modules():
        name = type(module).__name__
        if name in ("MOLE", "MOLEDGL"):
            counts[name] = counts.get(name, 0) + 1
    return counts


# Autograd-derived fairchem task properties that UMAWrapper can skip when
# ``active_outputs`` does not ask for them (see ``_gated_derivatives``).
_DERIVATIVE_PROPERTIES: frozenset[str] = frozenset({"forces", "stress", "hessian"})


def _resolve_inference_settings(settings: Any) -> Any:
    """Turn a ``key=value`` spec into ``InferenceSettings``; pass anything else through.

    ``"compile=false,merge_mole=false,tf32=true"`` builds
    ``InferenceSettings(compile=False, merge_mole=False, tf32=True)``, so one
    string can name any combination -- the fairchem presets (``"default"``,
    ``"turbo"``, ``"batch"``) cannot express, e.g., eager unmerged inference with TF32.
    Preset names and ``InferenceSettings`` instances are returned unchanged.

    Each value is converted to its field's declared type (``bool``, ``int``,
    ``float``, ``str``, ``None`` where optional, or a ``torch.dtype`` name such
    as ``float64``).

    Raises
    ------
    ValueError
        On an item that is not ``key=value``, a field ``InferenceSettings``
        does not have (a typo must not be silently dropped), or a value that
        does not fit the field's type (e.g. ``compile=1`` or a set-valued
        field, which must be given through ``InferenceSettings`` directly).
    """
    if not isinstance(settings, str) or "=" not in settings:
        return settings
    from fairchem.core.units.mlip_unit.api.inference import (  # noqa: PLC0415
        InferenceSettings,
    )

    hints = get_type_hints(InferenceSettings)
    fields: dict[str, Any] = {}
    for item in settings.split(","):
        if not item.strip():
            continue
        key, separator, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not separator or key not in hints:
            raise ValueError(
                f"inference_settings item {item.strip()!r} is not key=value with a field of "
                f"InferenceSettings ({sorted(hints)})"
            )
        fields[key] = _coerce_setting(key, raw, hints[key])
    return InferenceSettings(**fields)


def _coerce_setting(key: str, raw: str, hint: Any) -> Any:
    """Convert the string *raw* to the type *hint* of ``InferenceSettings.<key>``."""
    kinds = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
    lowered = raw.lower()
    if lowered in {"none", "null"} and type(None) in kinds:
        return None
    if bool in kinds and lowered in {"true", "false"}:
        return lowered == "true"
    for kind in (int, float):
        if kind in kinds:
            with contextlib.suppress(ValueError):
                return kind(raw)
    if torch.dtype in kinds:  # a string here can only name a dtype
        if isinstance(dtype := getattr(torch, raw, None), torch.dtype):
            return dtype
    elif str in kinds:
        return raw
    raise ValueError(f"inference_settings {key}={raw!r} does not fit its type {hint}")


@dataclass(frozen=True)
class _DerivativeTables:
    """As-loaded snapshot of what fairchem needs changed to skip derivatives.

    UMA's ``MLP_EFS_Head`` computes forces (and, with ``regress_config.stress``,
    stress alongside them) by autograd through the energy, gated by
    ``regress_config``. fairchem's post-processing then indexes the model output
    by every entry of two task tables -- ``_tasks`` in ``_process_outputs`` and
    ``_dataset_to_tasks`` in the ``collate_predictions`` wrapper around
    ``predict`` -- so both must list exactly the properties the head produces.
    """

    tasks: dict[str, Any]
    dataset_to_tasks: dict[str, list[Any]]
    forces: bool
    stress: bool


def _complete_cell(cell: torch.Tensor) -> torch.Tensor:
    """Replace zero lattice vectors by unit vectors orthogonal to the others.

    Batched, sync-free counterpart of ``ase.geometry.complete_cell`` (what
    fairchem's ``AtomicData.from_ase`` feeds its graph builder via
    ``get_cell(complete=True)``): a 2D slab with a zero out-of-plane vector gets
    the unit normal, a 1D wire with one vector ``a`` gets two unit vectors
    spanning the plane orthogonal to ``a``, and an all-zero cell becomes the
    identity. The completed cell is right-handed wherever vectors were added
    and is returned unchanged for systems with no zero vector.

    Parameters
    ----------
    cell : torch.Tensor
        Row-vector lattice ``[B, 3, 3]``.

    Returns
    -------
    torch.Tensor
        Completed lattice ``[B, 3, 3]``.
    """

    def unit(v: torch.Tensor) -> torch.Tensor:
        return v / v.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(v.dtype).tiny)

    def cyclic_normals(c: torch.Tensor) -> torch.Tensor:
        # Row i is unit(c[i+1] x c[i+2]), i.e. right-handed with the other two.
        return unit(torch.linalg.cross(c.roll(-1, dims=1), c.roll(-2, dims=1)))

    missing = ~cell.any(dim=-1, keepdim=True)  # [B, 3, 1]
    n_missing = missing.sum(dim=1, keepdim=True)  # [B, 1, 1]
    eye = torch.eye(3, dtype=cell.dtype, device=cell.device).expand_as(cell)
    cell = torch.where(n_missing == 3, eye, cell)
    # 1D: put a unit vector orthogonal to the lone vector ``a`` in the first
    # empty slot (crossing ``a`` with its least-aligned axis), leaving one gap.
    a = cell.sum(dim=1)
    axis = torch.nn.functional.one_hot(a.abs().argmin(dim=-1), 3).to(cell.dtype)
    first_gap = missing & (missing.cumsum(dim=1) == 1) & (n_missing == 2)
    cell = torch.where(first_gap, unit(torch.linalg.cross(a, axis))[:, None], cell)
    # 1D (second gap) and 2D: the unit normal of the other two vectors.
    return torch.where(~cell.any(dim=-1, keepdim=True), cyclic_normals(cell), cell)


def _fold_into_cell(
    pos: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    batch_idx: torch.Tensor,
) -> torch.Tensor:
    """Return *pos* translated by whole lattice vectors into its periodic cell.

    Each atom is moved by the integer lattice shift that brings its fractional
    coordinate into ``[0, 1)`` along every periodic direction of its system
    (a coordinate of exactly 1.0 maps to 0.0); non-periodic directions are left
    untouched. Only the integer image counts are detached; the shift is applied
    through *cell*, so a strained cell (autograd stress) moves folded atoms
    with the lattice. Gradients through *pos* pass unchanged and *pos* itself
    is not modified.
    Batched, sync-free and free of data-dependent control flow, so it traces
    under ``torch.compile``. Systems whose cell is singular (e.g. a zero
    placeholder cell) get no shift.

    Parameters
    ----------
    pos : torch.Tensor
        Cartesian positions ``[N, 3]``.
    cell : torch.Tensor
        Row-vector lattice ``[B, 3, 3]`` (``[B, 1, 3, 3]`` is accepted).
    pbc : torch.Tensor
        Per-system periodic flags ``[B, 3]`` (``[B, 1, 3]`` is accepted).
    batch_idx : torch.Tensor
        System index of every atom ``[N]``.

    Returns
    -------
    torch.Tensor
        Folded positions ``[N, 3]`` in ``pos.dtype``.
    """
    cell = cell.reshape(-1, 3, 3).to(pos.dtype)
    pbc = pbc.reshape(-1, 3).to(torch.bool)
    with torch.no_grad():
        # inv_ex never raises (no host sync); a singular cell yields non-finite
        # entries, which the ``isfinite`` mask below turns into a zero shift.
        inv_cell, _ = torch.linalg.inv_ex(cell)
        frac = torch.einsum("ni,nij->nj", pos.detach(), inv_cell[batch_idx])
        n_images = torch.floor(frac)
        keep = pbc[batch_idx] & torch.isfinite(n_images).all(dim=-1, keepdim=True)
        n_images = torch.where(keep, n_images, torch.zeros_like(n_images))
    return pos - torch.einsum("ni,nij->nj", n_images, cell[batch_idx])


# Fixed-shape caps for compiled MD. fairchem's compiled graph needs static
# shapes, but per-rank atom/edge counts drift across an MD trajectory, forcing
# repeated recompiles. We pad inputs to fixed per-rank capacities: the atom dim
# grows to ``n_cap`` with inert "dead" atoms and the edge dim to ``e_cap`` with
# dead edges longer than the cutoff (zero contribution). Caps grow on overflow
# and persist, so there is one recompile per grow, then steady state.
_CAP_GROWTH = 1.15  # fractional headroom over the first / overflowing real count
_DEAD_COORD = 1.0e4  # base coordinate for inert dead atoms (well outside any box)
# Cell-image multiple for a dead edge anchored on a real atom (node partition:
# no dead atoms to hang it off) — large enough that the periodic image sits well
# beyond any model cutoff, giving a zero envelope.
_DEAD_OFFSET_CELLS = 1000.0
# Round capacities up to a stride so step-to-step count fluctuation lands in the
# same bucket; edges swing more than atoms, so they get a coarser stride.
_CAP_STRIDE: dict[str, int] = {"n_cap": 64, "e_cap": 1024}


def _pad_capped_graph(
    backbone: Any,
    fc_data: Any,
    n_real: int,
    cap_state: dict[str, int],
    cap_atoms: bool = True,
) -> Any:
    """Pad ``fc_data`` to fixed per-rank atom/edge capacities for compiled MD.

    Builds the real edge list with fairchem's ``generate_graph``, then pads atoms
    to ``n_cap`` and edges to ``e_cap`` with inert dead atoms / dead edges and
    writes the fixed-shape ``edge_index`` / ``cell_offsets`` / ``nedges``. Mutates
    and returns ``fc_data``; the caller sets the backbone's ``otf_graph`` so it
    consumes these precomputed edges.

    ``cap_atoms`` selects whether the atom dim is capped too. Halo caps both
    (owned+ghost fluctuate per step). A graph-parallel node partition holds a
    *fixed* atom set (padding it would break the node all-gather routing, which is
    keyed on the unpadded owned count), so it caps edges only: the dead edge then
    hangs off the two farthest real anchors with a large cell offset so its
    envelope is zero.
    """
    import torch as _t  # noqa: PLC0415
    from fairchem.core.graph.compute import generate_graph  # noqa: PLC0415

    from nvalchemi.distributed.graph_padder import resolve_cap  # noqa: PLC0415

    device = fc_data.pos.device
    dtype = fc_data.pos.dtype

    # Real edges via fairchem's own graph generation.
    pbc = fc_data.pbc
    pbc2d = _t.atleast_2d(pbc)
    gd = generate_graph(
        fc_data,
        cutoff=backbone.cutoff,
        max_neighbors=backbone.max_neighbors,
        enforce_max_neighbors_strictly=backbone.enforce_max_neighbors_strictly,
        radius_pbc_version=backbone.radius_pbc_version,
        pbc=pbc2d,
    )
    edge_index = gd["edge_index"]  # (2, E)
    cell_offsets = gd["cell_offsets"].to(dtype)  # (E, 3)

    # Node partition (cap_atoms=False): the full geometry is replicated, so the
    # graph above spans all atoms — keep only the edges whose receiver this rank
    # owns (the contiguous ``[nlo : nlo+n_owned)`` block), matching the node-wise
    # work the backbone runs on the owned slice. ``nlo`` also anchors the dead
    # edge below so its receiver maps to row zero in the local scatter target.
    nlo = 0
    if not cap_atoms:
        from nvalchemi.distributed._core.context import (  # noqa: PLC0415
            current_dd_context,
        )

        nlo, n_owned = _node_partition_bounds(current_dd_context())
        keep = (edge_index[1] >= nlo) & (edge_index[1] < nlo + n_owned)
        edge_index = edge_index[:, keep].contiguous()
        cell_offsets = cell_offsets[keep].contiguous()
    e_real = int(edge_index.shape[1])

    # Persistent grow-only per-rank caps. Halo reserves >= 2 dead-atom slots for
    # the dead edge's anchors; a node partition caps atoms at exactly n_real
    # (fixed atom set — see the docstring) and anchors the dead edge on real atoms.
    if cap_atoms:
        n_cap = resolve_cap(
            cap_state,
            "n_cap",
            n_real,
            initial_factor=_CAP_GROWTH,
            grow_factor=_CAP_GROWTH,
            stride=_CAP_STRIDE["n_cap"],
            extra=2,
        )
    else:
        n_cap = n_real
    e_cap = resolve_cap(
        cap_state,
        "e_cap",
        e_real,
        initial_factor=_CAP_GROWTH,
        grow_factor=_CAP_GROWTH,
        stride=_CAP_STRIDE["e_cap"],
    )
    n_dead = n_cap - n_real
    e_dead = e_cap - e_real

    # Pad atoms with inert dead atoms (Z=0, batch=0, no edges reference them).
    # Two anchors sit far apart so the dead-edge length exceeds the cutoff.
    if n_dead > 0:
        dead_pos = _t.zeros(n_dead, 3, dtype=dtype, device=device)
        dead_pos[:, 0] = _DEAD_COORD
        if n_dead >= 2:
            dead_pos[1, 0] = _DEAD_COORD + 2.0 * float(backbone.cutoff)
        fc_data.pos = _t.cat([fc_data.pos, dead_pos], dim=0)
        fc_data.atomic_numbers = _t.cat(
            [
                fc_data.atomic_numbers,
                _t.zeros(n_dead, dtype=fc_data.atomic_numbers.dtype, device=device),
            ],
            dim=0,
        )
        fc_data.batch = _t.cat(
            [fc_data.batch, _t.zeros(n_dead, dtype=fc_data.batch.dtype, device=device)],
            dim=0,
        )
        # Keep natoms summing to n_cap by charging the dead atoms to system 0.
        fc_data.natoms = fc_data.natoms.clone()
        fc_data.natoms[0] = fc_data.natoms[0] + n_dead
        fixed = getattr(fc_data, "fixed", None)
        if fixed is not None:
            fc_data.fixed = _t.cat(
                [fixed, _t.zeros(n_dead, dtype=fixed.dtype, device=device)], dim=0
            )
        tags = getattr(fc_data, "tags", None)
        if tags is not None:
            fc_data.tags = _t.cat(
                [tags, _t.zeros(n_dead, dtype=tags.dtype, device=device)], dim=0
            )

    # Pad edges with inert dead edges (zero envelope, hence zero contribution).
    # With dead atoms (halo): hang the edge off the two dead anchors at indices
    # [n_real, n_real+1], whose 2*cutoff separation gives a zero envelope.
    # Without dead atoms (node partition): self-loop on this rank's first owned
    # atom ``nlo`` (so it stays an owned receiver and maps to local row zero)
    # with a large cell offset so the image sits well beyond the cutoff.
    if e_dead > 0:
        if n_dead >= 2:
            a, b = n_real, n_real + 1
            dead_co = _t.zeros(e_dead, 3, dtype=dtype, device=device)
        else:
            a = b = nlo
            dead_co = _t.zeros(e_dead, 3, dtype=dtype, device=device)
            dead_co[:, 0] = _DEAD_OFFSET_CELLS
        dead_ei = _t.tensor(
            [[a] * e_dead, [b] * e_dead], dtype=edge_index.dtype, device=device
        )
        edge_index = _t.cat([edge_index, dead_ei], dim=1)
        cell_offsets = _t.cat([cell_offsets, dead_co], dim=0)

    fc_data.edge_index = edge_index
    fc_data.cell_offsets = cell_offsets
    fc_data.nedges = _t.tensor([edge_index.shape[1]], dtype=_t.long, device=device)
    return fc_data


class _UMAGraphPadder:
    """UMA's :class:`~nvalchemi.distributed.graph_padder.GraphPadder`.

    UMA rebuilds its edge list inside the padder via fairchem's ``generate_graph``,
    so the edge count is known only partway through :meth:`pad`. The padder owns
    the whole caps lifecycle: graph rebuild + dead-atom/dead-edge padding
    (:meth:`pad`), the backbone ``otf_graph`` save/restore (:meth:`restore`), and
    the per-atom dead-row strip (:meth:`unpad`).
    """

    def __init__(self, backbone: Any) -> None:
        self._backbone = backbone
        # Real owned+ghost atom count of the last padded graph, saved by pad() so
        # unpad() knows where the dead rows begin. One forward at a time.
        self._n_real: int | None = None
        # Backbone ``otf_graph`` flag saved while the fixed-shape graph is in use;
        # ``None`` means not currently padded.
        self._orig_otf_graph: bool | None = None

    def pad(self, data: Any, cap_state: dict[str, int], cap_atoms: bool = True) -> Any:
        """Rebuild and pad the fairchem graph to fixed per-rank caps.

        Parameters
        ----------
        data : Any
            The fairchem ``AtomicData`` graph to pad in place.
        cap_state : dict[str, int]
            Persistent per-rank capacity state (``n_cap`` / ``e_cap``).
        cap_atoms : bool
            Whether to cap the atom dim too (halo: owned+ghost fluctuate) or pad
            edges only (graph-parallel node partition: fixed atom set). Supplied
            by the active strategy via :meth:`DistributedContext.maybe_pad_graph`.

        Returns
        -------
        Any
            ``data``, padded to fixed shapes. For halo (``cap_atoms=True``) it also
            switches the backbone to ``otf_graph=False`` so it consumes the
            precomputed edges; :meth:`restore` puts the flag back. For a node
            partition (``cap_atoms=False``) the ``_generate_graph`` adapter flips
            ``otf_graph`` on the *runtime* backbone instead — under DD the backbone
            captured here can be a different instance than the one that runs.
        """
        self._n_real = int(data.pos.shape[0])
        out = _pad_capped_graph(
            self._backbone, data, self._n_real, cap_state, cap_atoms=cap_atoms
        )
        if cap_atoms:
            self._orig_otf_graph = self._backbone.otf_graph
            self._backbone.otf_graph = False
        return out

    def unpad(self, output: dict[str, Any]) -> dict[str, Any]:
        """Strip the inert dead-atom rows from per-atom outputs.

        Parameters
        ----------
        output : dict[str, Any]
            The raw fairchem output dict (per-atom ``forces`` are padded).

        Returns
        -------
        dict[str, Any]
            ``output`` with ``forces`` sliced back to the real atom count.
        """
        if self._n_real is not None and "forces" in output:
            output["forces"] = output["forces"][: self._n_real]
        return output

    def restore(self) -> None:
        """Restore the backbone's ``otf_graph`` flag.

        Idempotent: a no-op when no pad happened. Called in a ``finally`` so a
        forward error never leaves the backbone stuck on the fixed-shape path.

        Returns
        -------
        None
        """
        if self._orig_otf_graph is not None:
            self._backbone.otf_graph = self._orig_otf_graph
            self._orig_otf_graph = None


@torch._dynamo.disable  # type: ignore[misc]
def _eager_block_refresh(x: "torch.Tensor") -> "torch.Tensor":
    """Eager ghost-row refresh of the per-node features ``x``.

    Delegates to :func:`~nvalchemi.distributed.helpers.refresh_neighbors`, which
    halo-exchanges this rank's owned rows into its ghost rows. The
    ``@torch._dynamo.disable`` is load-bearing: it re-reads the per-step halo
    routing eagerly instead of baking the first step's into the compiled graph,
    keeping the collective in lockstep across ranks. The backward routes ghost-row
    gradients to owners; single-process is the identity.
    """
    return refresh_neighbors(x)


@distributed_method
def _distributed_escn_block_forward(
    ctx: Any,
    original: Any,
    block_self: Any,
    x: "torch.Tensor",
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Refresh this rank's neighbor rows of the block input under DD.

    A message-passing block reads each node's neighbors, so the input's
    neighbor rows must be current. ``refresh_neighbors`` makes them so per the
    active policy: the ghost-row exchange under :class:`RefreshOnlyHaloPolicy`
    (UMA's halo). The cross-rank recombine of the *message* lives on the
    aggregation op (:func:`_distributed_edgewise_fold` on ``Edgewise.forward``),
    not here — the block output is residual + a node-wise nonlinearity, so
    folding it would double-count the residual.

    ``@distributed_method`` runs the stock block off any distributed path.

    Parameters
    ----------
    ctx : DistributedContext
        The live context (supplied by :func:`distributed_method`; unused here).
    original : callable
        The unpatched ``eSCNMD_Block.forward``.
    block_self : eSCNMD_Block
        The block instance.
    x : torch.Tensor
        Per-node features over this rank's node rows.
    *args, **kwargs
        Remaining block-forward arguments, passed through unchanged.

    Returns
    -------
    Any
        The block's output, computed on neighbor-refreshed input features.
    """
    return original(block_self, _eager_block_refresh(x), *args, **kwargs)


@distributed_method
def _distributed_edgewise_fold(
    ctx: Any, original: Any, edgewise_self: Any, *args: Any, **kwargs: Any
) -> Any:
    """Recombine an ``Edgewise`` block's edge→node aggregation across ranks.

    ``Edgewise.forward`` returns the pure per-node aggregated message (the
    edge→node sum, before the block's residual add and node-wise MLP). That is
    the one quantity whose cross-rank parts must be summed under domain
    decomposition, so :func:`scatter_to_owners` folds it per the active policy:
    the identity under :class:`RefreshOnlyHaloPolicy` (UMA's aggregation is
    owned-complete from the ghost shell). Folding here — not on the block output
    — keeps the residual and the node-wise nonlinearity off the collective.
    """
    return scatter_to_owners(original(edgewise_self, *args, **kwargs))


@distributed_method
def _distributed_edge_degree_fold(
    ctx: Any, original: Any, ed_self: Any, x: "torch.Tensor", *args: Any, **kwargs: Any
) -> Any:
    """Recombine the pre-block ``EdgeDegreeEmbedding`` aggregation across ranks.

    ``EdgeDegreeEmbedding.forward`` returns ``x + scatter(edge_contributions)``:
    the initial node embedding plus an edge→node sum that seeds message passing.
    Like the per-block :func:`_distributed_edgewise_fold`, only the edge sum may
    cross ranks — the residual ``x`` is already replicated. So fold the
    aggregation delta (``out - x``) per the active policy and re-add ``x``: the
    identity under :class:`RefreshOnlyHaloPolicy` (owned-complete from the ghost
    shell). Folding the aggregation delta — not the block output — keeps the
    already-replicated residual ``x`` off the collective.
    """
    out = original(ed_self, x, *args, **kwargs)
    return x + scatter_to_owners(out - x)


def _is_node_partition(ctx: Any) -> bool:
    """True when the active policy is node-partition graph-parallel.

    Node-partition runs the backbone on this rank's owned atom block (the
    backbone's node-wise inputs are sliced to it), so its per-system reductions
    are LOCAL owned partials with ``owned_offset == 0``; the halo / node-replicate
    paths run over the owned+ghost or full node set and use the OWNED scope."""
    from nvalchemi.distributed._core.storage_policy import (  # noqa: PLC0415
        GraphParallelPolicy,
    )

    return isinstance(ctx.policy, GraphParallelPolicy)


def _node_partition_bounds(ctx: Any) -> tuple[int, int]:
    """This rank's ``(offset, count)`` block in the rank-ordered full node set.

    The node-partition policy assigns each rank a contiguous balanced block of
    the global atoms; the all-gathered node tensor is in rank order, so the owned
    block is ``[offset : offset + count]``."""
    meta = ctx.gather_meta
    rank, world = ctx.rank, ctx.world_size
    # One host sync instead of ``world`` (the old ``[int(...) for r in range(world)]``
    # did a device→host sync per rank every forward). ``bincount`` counts all ranks
    # in one reduction; a single ``.tolist()`` brings them over. Counts are static
    # across MD steps, but this runs on the eager (dynamo-disabled) graph adapter.
    counts = torch.bincount(meta.owner_rank, minlength=world).tolist()
    return sum(counts[:rank]), counts[rank]


@torch._dynamo.disable  # type: ignore[misc]
@distributed_method
def _distributed_partition_graph(
    ctx: Any,
    original: Any,
    backbone_self: Any,
    data_dict: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Restrict the backbone's node-wise work to this rank's owned atom block.

    The node-partition graph-parallel path replicates the full geometry. The graph
    padder has already precomputed the fixed-shape edge set restricted to this
    rank's owned receivers (``otf_graph=False``), so ``original`` here just derives
    the per-edge distances for it. This adapter then slices the per-node inputs
    (atomic numbers, system index) to the owned ``[nlo : nlo+n_owned)`` block and
    maps each global edge receiver to its owned-local row in ``scatter_target``.
    The node slice runs *after* fairchem's ``forward`` stashes
    ``atomic_numbers_full`` (from the full ``atomic_numbers`` at entry), so the edge
    source/target embeddings still index global senders; the per-layer sender
    all-gather is injected at ``Edgewise`` (:func:`_distributed_edgewise_gather`).

    ``@torch._dynamo.disable`` keeps the slice eager per call under compile (the
    live partition offset is read each step, never baked into the traced graph).
    """
    # Consume the padder's precomputed fixed-shape edges via the otf-off else-branch
    # on the *runtime* backbone. The padder flips ``otf_graph`` only for halo; under
    # a node partition the padder's captured backbone can be a different instance
    # than this one, so force the flag here (restored right after graph gen).
    saved_otf = backbone_self.otf_graph
    backbone_self.otf_graph = False
    try:
        gd = original(backbone_self, data_dict, *args, **kwargs)
    finally:
        backbone_self.otf_graph = saved_otf
    nlo, n_owned = _node_partition_bounds(ctx)
    data_dict["atomic_numbers"] = data_dict["atomic_numbers"][nlo : nlo + n_owned]
    data_dict["batch"] = data_dict["batch"][nlo : nlo + n_owned]
    scatter_target = gd["edge_index"][1] - nlo
    if scatter_target.numel() and (
        (scatter_target < 0).any() or (scatter_target >= n_owned).any()
    ):
        raise RuntimeError(
            "UMA graph partition contains an edge whose receiver is outside "
            "this rank's owned atom block."
        )
    data_dict["scatter_target"] = scatter_target
    return gd


@distributed_method
def _distributed_edgewise_gather(
    ctx: Any,
    original: Any,
    edgewise_self: Any,
    x: "torch.Tensor",
    x_edge: "torch.Tensor",
    edge_index: "torch.Tensor",
    wigner: "torch.Tensor",
    wigner_inv_envelope: "torch.Tensor",
    total_atoms_across_gp_ranks: int,
    scatter_target: "torch.Tensor | None" = None,
    gp_ctx: Any = None,
) -> Any:
    """All-gather owned node features to the full set for the conv (node-partition).

    The node-partition policy runs the block on this rank's owned features; the
    convolution reads source features for globally-indexed edges, so all-gather
    the owned rows to the full replicated tensor (``refresh_neighbors`` → the
    policy's owned→full all-gather, reduce-scatter on the backward) and run
    ``Edgewise.forward_chunk`` with the *owned* row count and Fairchem's
    precomputed owned-local ``scatter_target``.
    Replaces — not wraps — ``Edgewise.forward``, bypassing the stock ``gp_utils``
    gather branch and activation-checkpoint chunking (graph parallel disables AC).

    ``@distributed_method`` falls back to the stock forward off any distributed
    path (single process).
    """
    if scatter_target is None:
        raise RuntimeError(
            "Fairchem did not provide scatter_target for UMA graph partitioning."
        )
    n_owned = x.shape[0]
    x_full = refresh_neighbors(x)
    return edgewise_self.forward_chunk(
        x_full,
        n_owned,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        scatter_target,
    )


def _distributed_reduce_node_to_system(
    node_values: "torch.Tensor",
    batch: "torch.Tensor",
    num_systems: int,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Halo-aware replacement for fairchem ``reduce_node_to_system``.

    Under domain decomposition ``node_values`` arrives over this rank's
    ``owned + ghost`` atoms, so the stock per-system reduce would leave a
    rank-local value. Per-node energy (1-D) reduces owned rows only and all-reduces
    in fp64 to the global per-system energy; the per-atom virial (multi-D) reduces
    all local rows here, deferring the cross-rank sum to consolidation.
    ``energy_part`` equals ``reduced`` (fairchem derives forces/stress from it via
    autograd). Single-process falls back to the stock reduce.

    Parameters
    ----------
    node_values : torch.Tensor
        Per-node values over this rank's owned+ghost atoms — 1-D for energy,
        multi-D for the virial.
    batch : torch.Tensor
        Per-node system index, ``(n_local,)``.
    num_systems : int
        Number of systems in the (global) batch.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(reduced, energy_part)`` — both the per-system value fairchem expects;
        equal here.
    """
    import torch as _t  # noqa: PLC0415

    if current_dd_context().is_distributed:
        if node_values.dim() == 1:
            # Per-node energy. Node-partition: a LOCAL owned partial (the backbone
            # ran on this rank's owned atoms, offset 0; the framework SUM-reduces
            # across ranks). Halo / node-replicate: owned-only scatter + all-reduce
            # → global per-system energy, replicated.
            scope = (
                Scope.LOCAL if _is_node_partition(current_dd_context()) else Scope.OWNED
            )
            reduced = system_sum(node_values, batch, num_systems, scope=scope)
            return reduced, reduced

        # Per-atom virial: scatter all local rows with no all-reduce here; the
        # cross-rank sum is deferred to consolidation (all-reducing now would
        # double-count fairchem's un-reduced per-rank cell-virial term).
        out_shape = (num_systems,) + tuple(node_values.shape[1:])
        sysv = _t.zeros(out_shape, device=node_values.device, dtype=node_values.dtype)
        flat = node_values.reshape(node_values.shape[0], -1)
        sysv = (
            sysv.reshape(num_systems, -1).index_add(0, batch, flat).reshape(out_shape)
        )
        return sysv, sysv

    # Stock (non-distributed) path: nothing to all-reduce, so
    # ``reduced == system_values``.
    out_shape = (num_systems,) + tuple(node_values.shape[1:])
    system_values = _t.zeros(out_shape, device=node_values.device, dtype=_t.float64)
    if node_values.dim() == 1:
        system_values = system_values.index_add(0, batch, node_values.to(_t.float64))
    else:
        flat_node = node_values.reshape(node_values.shape[0], -1)
        system_values = (
            system_values.reshape(num_systems, -1)
            .index_add(0, batch, flat_node.to(_t.float64))
            .reshape(out_shape)
        )
    return system_values, system_values


@distributed_method
def _distributed_undo_refs(
    ctx: Any, original: Any, refs_self: Any, batch: Any, tensor: "torch.Tensor"
) -> "torch.Tensor":
    """Halo-aware replacement for ``ElementReferences.undo_refs``.

    fairchem adds the element-reference energy back by reducing ``ref[Z]`` over
    this rank's owned + ghost atoms, but the model energy was reduced owned-only
    (see :func:`_distributed_reduce_node_to_system`), so including ghost references
    over-counts. The fix sums references over owned atoms only, then all-reduces
    across the mesh. ``@distributed_method`` falls back to stock off the halo path.

    Parameters
    ----------
    ctx : DistributedContext
        The live context, used for ``n_owned``.
    original : callable
        The unpatched ``ElementReferences.undo_refs``.
    refs_self : ElementReferences
        The element-references module.
    batch : Any
        fairchem batch carrying ``atomic_numbers_full`` / ``batch_full``.
    tensor : torch.Tensor
        Per-system energies ``(num_systems, …)`` to add references onto.

    Returns
    -------
    torch.Tensor
        ``tensor`` plus the global owned-only reference sum, replicated per rank.
    """
    num_systems = int(tensor.shape[0])
    elem_refs = refs_self.element_references
    # Node-partition reduced its energy over this rank's owned atoms (offset 0),
    # so add references over the owned-sliced atoms as a LOCAL partial (the
    # framework SUM-reduces across ranks). Halo / node-replicate reduce the full
    # owned+ghost (or full) node set with the offset-aware OWNED scope, so the
    # ``_full`` rows are passed and ``system_sum`` slices this rank's owned rows.
    if _is_node_partition(current_dd_context()):
        z_src, batch_src, scope = batch.atomic_numbers, batch.batch, Scope.LOCAL
    else:
        z_src, batch_src, scope = (
            batch.atomic_numbers_full,
            batch.batch_full,
            Scope.OWNED,
        )
    z = z_src.to(dtype=torch.long, device=elem_refs.device)
    per_atom = elem_refs[z].to(dtype=tensor.dtype)
    ref_sum = system_sum(per_atom, batch_src, num_systems, scope=scope)
    return tensor + ref_sum.view(tensor.shape)


def _distributed_balance_channels_batched(
    emb: "torch.Tensor",
    target: "torch.Tensor",
    natoms: "torch.Tensor",
    batch: "torch.Tensor",
    start_idx: int,
    end_idx: int,
    target_offset: float = 0.0,
) -> "torch.Tensor":
    """DD-aware replacement for fairchem ``balance_channels_batched``.

    UMA 1.2+ checkpoints (``charge_balanced_channels`` / ``spin_balanced_channels``
    in the backbone config; uma-s-1p1 has none) shift the ``l=0`` coefficients of
    a few channels after every message-passing layer so that each system's sum over
    its atoms equals its charge (or spin - 1). Fairchem sums every row it holds and
    all-reduces only under its own ``gp_utils``. Under domain decomposition the rows
    are this rank's owned + ghost (+ dead caps) atoms, so that sum is rank-local
    and over-counts the ghost shell, and every layer then shifts each rank's
    features by a different, wrong amount (2-GPU A100, uma-s-1p2p1, 864 bcc Fe:
    energy 61.8 eV off).

    Here the per-system channel sum and atom count cover owned rows only and are
    all-reduced across the mesh (:attr:`Scope.OWNED`), so every rank applies the
    single-process correction to all of its rows, ghosts included. Off the
    distributed path it is fairchem's computation.

    Parameters
    ----------
    emb : torch.Tensor
        Node embeddings ``(n_rows, sph_features, channels)``.
    target : torch.Tensor
        Per-system target sum ``(num_systems,)`` (charge or spin).
    natoms : torch.Tensor
        Per-system atom count ``(num_systems,)``; used off the distributed path
        only (under DD the global count is reduced from the owned rows).
    batch : torch.Tensor
        Per-row system index ``(n_rows,)``.
    start_idx, end_idx : int
        The contiguous channel range to balance, ``[start_idx, end_idx)``.
    target_offset : float, default 0.0
        Subtracted from ``target`` (1.0 for spin).

    Returns
    -------
    torch.Tensor
        A copy of ``emb`` with the channel range balanced to the target sums.
    """
    out_emb = emb.clone()
    num_systems = int(natoms.shape[0])
    channels = emb[:, 0, start_idx:end_idx]
    if current_dd_context().is_distributed:
        sums = system_sum(channels, batch, num_systems, scope=Scope.OWNED)
        count = system_sum(
            channels.new_ones(channels.shape[0], 1),
            batch,
            num_systems,
            scope=Scope.OWNED,
        )
    else:
        sums = channels.new_zeros(num_systems, channels.shape[1]).index_add_(
            0, batch, channels
        )
        count = natoms.unsqueeze(1)
    target_sums = (target - target_offset).unsqueeze(1).expand(-1, channels.shape[1])
    corrections = (sums - target_sums) / count
    out_emb[:, 0, start_idx:end_idx] = channels - corrections.to(emb.dtype)[batch]
    return out_emb


@distributed_method
def _distributed_get_composition_info(
    ctx: Any, original: Any, backbone_self: Any, data: Any
) -> Any:
    """Caps-aware replacement for ``eSCNMDBackbone._get_composition_info``.

    Under fixed-shape caps the input carries inert dead atoms (``Z=0``) appended
    beyond ``n_padded`` (see :func:`_pad_capped_graph`). Their count varies step to
    step, so histogramming them would drift the composition and trip fairchem's
    MoLE consistency check; the histogram covers the real ``owned+ghost`` atoms
    only. ``@distributed_method`` falls back to stock off the halo path.

    Parameters
    ----------
    ctx : DistributedContext
        The live context, used for ``n_padded`` (the real owned+ghost count).
    original : callable
        The unpatched ``eSCNMDBackbone._get_composition_info``.
    backbone_self : eSCNMDBackbone
        The backbone instance.
    data : Any
        fairchem batch (its ``atomic_numbers`` includes the dead atoms).

    Returns
    -------
    Any
        ``(composition, charge, spin, dataset)`` with the composition histogram
        over the real atoms only.
    """
    n = ctx.n_padded
    an = data.atomic_numbers[:n].to(torch.int)
    composition = data.atomic_numbers.new_zeros(
        backbone_self.max_num_elements, dtype=torch.int
    ).index_add(0, an, torch.ones(n, dtype=torch.int, device=an.device))
    return (
        composition,
        getattr(data, "charge", None),
        getattr(data, "spin", None),
        getattr(data, "dataset", [None]),
    )


@distributed_method
def _distributed_merged_mole_consistency_info(
    ctx: Any, original: Any, backbone_self: Any, data: Any
) -> Any:
    """Caps-aware replacement for ``_get_merged_mole_consistency_info``.

    fairchem 2.21's merged-MoLE guard (``merge_mole`` inference path) histograms
    the first system's atoms and asserts the *normalized* composition matches the
    composition the experts were merged on. Under fixed-shape caps the input
    carries inert dead atoms (``Z=0``) appended beyond ``n_padded`` (see
    :func:`_pad_capped_graph`); their ``Z=0`` bin drifts the normalized histogram
    and trips the ``rtol=1e-5`` assert. Histogram the real ``owned+ghost`` atoms
    only (normalization makes the ghost shell inert for same-element shells). This
    is the 2.21 home of what :func:`_distributed_get_composition_info` guarded on
    fairchem <=2.19. ``@distributed_method`` falls back to stock off the halo path.
    """
    backbone_self._assert_all_mole_info_consistent(data)
    n = ctx.n_padded
    batch = data.batch[:n]
    first = batch == 0
    first_an = data.atomic_numbers[:n][first].to(torch.int)
    composition = data.atomic_numbers.new_zeros(
        backbone_self.max_num_elements, dtype=torch.int
    ).index_add(
        0,
        first_an,
        torch.ones(first_an.shape[0], dtype=torch.int, device=first_an.device),
    )
    charge = getattr(data, "charge", None)
    spin = getattr(data, "spin", None)
    dataset = getattr(data, "dataset", [None])
    return (
        composition,
        charge[0:1] if isinstance(charge, torch.Tensor) else charge,
        spin[0:1] if isinstance(spin, torch.Tensor) else spin,
        dataset[0:1] if isinstance(dataset, (list, torch.Tensor)) else dataset,
    )


@distributed_method
def _distributed_set_mole_coefficients(
    ctx: Any,
    original: Any,
    backbone_self: Any,
    atomic_numbers_full: "torch.Tensor",
    batch_full: "torch.Tensor",
    csd_mixed_emb: "torch.Tensor",
) -> Any:
    """Caps-aware replacement for ``eSCNMDMoeBackbone.set_MOLE_coefficients``.

    Fairchem chooses the merged MoLE weights from the average atom composition.
    In a distributed run, each rank also holds ghost atoms and ``Z=0`` padding.
    Including those rows changes the average and can give each rank different
    merged weights.

    Instead, this adapter keeps only the real atoms owned by each rank, sums their
    composition embeddings across all ranks, and divides by the global atom count.
    The result matches the composition average from a single-GPU run. The wrapper
    moves Fairchem's one-time lazy merge to CUDA before this method runs, so the
    reduction uses the existing NCCL process group without copying data to CPU.
    Outside distributed inference, ``@distributed_method`` calls Fairchem's method
    unchanged.

    Parameters
    ----------
    ctx : DistributedContext
        The live context, used for ``n_owned`` via :func:`system_sum`.
    original : callable
        The unpatched ``set_MOLE_coefficients``.
    backbone_self : eSCNMDMoeBackbone
        The MoLE backbone instance.
    atomic_numbers_full : torch.Tensor
        Per-atom numbers over ``owned + ghost + dead`` rows.
    batch_full : torch.Tensor
        Per-atom system index over the same rows.
    csd_mixed_emb : torch.Tensor
        The charge/spin/dataset embedding, ``(num_systems, sphere_channels)``.

    Returns
    -------
    Any
        ``None`` — the coefficients are written onto
        ``backbone_self.global_mole_tensors`` in place, matching fairchem.
    """
    # With no composition-dependent experts there is nothing distribution-specific.
    if backbone_self.num_experts == 0 or not getattr(
        backbone_self, "use_composition_embedding", False
    ):
        return original(backbone_self, atomic_numbers_full, batch_full, csd_mixed_emb)

    nsys = int(csd_mixed_emb.shape[0])
    # Distributed CUDA inference is the only path that needs this override. A CPU
    # call cannot use the NCCL mesh, so leave it to Fairchem's local implementation.
    if not atomic_numbers_full.is_cuda:
        return original(backbone_self, atomic_numbers_full, batch_full, csd_mixed_emb)

    with torch.autocast(device_type=atomic_numbers_full.device.type, enabled=False):
        # system_sum selects owned rows before the all-reduce. Ghost atoms and the
        # Z=0 rows used to hold compiled shapes therefore contribute nothing.
        comp_by_atom = backbone_self.composition_embedding(atomic_numbers_full)
        comp_sum = system_sum(comp_by_atom, batch_full, nsys, scope=Scope.OWNED)
        ones = comp_by_atom.new_ones(comp_by_atom.shape[0], 1)
        count = system_sum(ones, batch_full, nsys, scope=Scope.OWNED)

        # UMA-S-1.2 intentionally retains Fairchem's historical zero-seeded mean.
        include_self = 1.0 if backbone_self.model_id == "UMA-S-1.2" else 0.0
        composition = comp_sum / (count + include_self).clamp_min(1.0)

        embeddings = [composition.unsqueeze(0), csd_mixed_emb[None]]
        pre_norm = backbone_self.routing_mlp(
            torch.vstack(embeddings).transpose(0, 1).reshape(nsys, -1)
        )
        backbone_self.global_mole_tensors.expert_mixing_coefficients = (
            backbone_self.mole_expert_coefficient_norm(
                backbone_self.mole_dropout(pre_norm)
            )
        )
    return None


@OptionalDependency.UMA.require
class UMAWrapper(nn.Module, BaseModelMixin):
    """Wrapper for fairchem's UMA (Universal Models for Atoms).

    Wraps a :class:`fairchem.core.units.mlip_unit.MLIPPredictUnit` — the
    level at which energy / forces / stress are computed by fairchem
    (the raw backbone only produces node embeddings). Task is fixed at
    construction; ``active_outputs`` selects which declared outputs are returned.

    Parameters
    ----------
    predict_unit : fairchem.core.units.mlip_unit.MLIPPredictUnit
        Pre-loaded UMA prediction unit configured to produce energy, forces,
        and stress for ``task_name``. The wrapper uses its prediction tasks as
        supplied. Use :meth:`from_checkpoint` to configure OMol stress during
        checkpoint loading.
    task_name : str
        UMA task: one of ``_UMA_TASKS``. Determines which per-task head
        in the multi-task model is used. OMol accepts cell-less molecular
        inputs and defaults to neutral charge and singlet spin; with a supplied
        cell, omitted PBC defaults to periodic for OMol.
    train : bool
        ``False`` (default) freezes all weights for inference (lossless for
        autograd forces); ``True`` keeps fairchem's trainable/frozen split
        so weights stay exposed for fine-tuning.

    Attributes
    ----------
    model_config : ModelConfig
        Output, autograd, and neighbor configuration.
    task_name : str
        The UMA task this wrapper is pinned to.
    """

    def __init__(
        self,
        predict_unit: "MLIPPredictUnit",
        task_name: UMATask = "omol",
        train: bool = False,
    ) -> None:
        super().__init__()
        if task_name not in _UMA_TASKS:
            raise ValueError(
                f"UMAWrapper task_name {task_name!r} must be one of {get_args(UMATask)}"
            )

        # Validate that the checkpoint actually supports this task —
        # surface the error at construction, not on first forward.
        available = list(predict_unit.dataset_to_tasks.keys())
        if task_name not in available:
            raise ValueError(
                f"Checkpoint does not ship a '{task_name}' head. "
                f"Available: {available}. Load a different checkpoint "
                f"or pick one of the available tasks."
            )

        self.predict_unit = predict_unit
        self.task_name = task_name
        # MoLE layers as built, before any lazy merge_mole fold on first call.
        self.mole_layer_counts = _mole_layer_counts(predict_unit)
        self._cutoff = self._extract_cutoff()
        # Snapshot before anything prunes the tables: fairchem builds them in
        # MLIPPredictUnit.__init__, so this is the full as-loaded set.
        self._derivative_tables = self._snapshot_derivative_tables()
        self._warned_ungated = False

        outputs = frozenset({"energy", "forces", "stress"})

        self.model_config = ModelConfig(
            outputs=outputs,
            autograd_outputs=frozenset({"forces", "stress"}),
            autograd_inputs=frozenset({"positions"}),
            # Keep one config shape across tasks; the adapter fills charge and
            # spin defaults, and the input adapter supplies missing cells/PBC.
            required_inputs=frozenset(),
            optional_inputs=frozenset({"cell", "charge", "spin", "tags"}),
            supports_pbc=True,
            needs_pbc=task_name != "omol",
            neighbor_config=NeighborConfig(
                cutoff=self._cutoff,
                format=NeighborListFormat.COO,
                half_list=False,
            ),
            active_outputs=set(outputs),
        )

        # Inference (train=False): freeze all weights — conservative forces
        # come from autograd w.r.t. positions, so this is lossless and avoids
        # building a weight-grad graph each forward. Training: leave fairchem's
        # loaded trainable/frozen split intact so weights stay exposed.
        self._train = train
        if not train:
            for p in self.predict_unit.model.parameters():
                p.requires_grad_(False)
        self.train(train)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        name_or_path: str | Path,
        task_name: UMATask = "omol",
        device: str | torch.device = "cpu",
        inference_settings: "InferenceSettings | str" = "default",
        overrides: dict | None = None,
        train: bool = False,
        moe_layer_type: MoLELayerType = "auto",
    ) -> "UMAWrapper":
        """Resolve and load a UMA checkpoint.

        Accepts either a registered model name
        (``"uma-s-1p1"`` / ``"uma-s-1p2"`` / ``"uma-m-1p1"``) or a
        local filesystem path to a ``.pt`` file. The multi-task
        checkpoints ship all five task heads; ``task_name`` picks which
        one the wrapper exposes via :attr:`model_config.active_outputs`.

        Parameters
        ----------
        name_or_path : str | Path
            Registered model name (see
            ``fairchem.core.calculate.pretrained_mlip.available_models``)
            or a local file path.
        task_name : str
            One of ``omol``, ``omat``, ``oc20``, ``odac``, ``omc``.
            Defaults to ``omol`` (OMol25); override explicitly for OMat
            crystals, catalysis, direct air capture, or molecular crystals.
        device : str | torch.device
            Target device for inference. Defaults to ``"cpu"``.
        inference_settings : InferenceSettings | str
            fairchem inference configuration: a preset name (``"default"``,
            ``"batch"``, or ``"turbo"``), a comma-separated ``key=value`` spec of
            ``InferenceSettings`` fields (e.g.
            ``"compile=false,merge_mole=false,tf32=true,activation_checkpointing=false"``,
            for composition-changing Monte Carlo), or a
            ``fairchem.core.units.mlip_unit.api.inference.InferenceSettings``
            instance. ``torch.compile`` is reached through this argument
            — see the module docstring's *torch.compile* section.
            Defaults to ``"default"``.
            For ``task_name="omol"``, a copied settings object adds ``"omol"``
            to ``predict_untrained_stress`` before loading the checkpoint.
        overrides : dict | None
            Optional overrides forwarded to fairchem's inference-settings
            builder.
        train : bool
            If ``False`` (default), freeze all weights for inference —
            lossless, since conservative forces come from autograd on
            positions. If ``True``, keep fairchem's loaded trainable/frozen
            split so weights remain exposed for fine-tuning. Note: the
            ``forward`` path goes through fairchem's inference ``predict``
            (eval mode, detached forces); gradient-based training requires a
            separate path through the raw model.
        moe_layer_type : {"auto", "pytorch", "dgl"}
            Implementation of the backbone's mixture-of-linear-experts layers
            when they stay unmerged (``merge_mole=False``). ``"dgl"`` is
            fairchem's name for the ``fairchem_cpp`` ``segment_mm`` CUDA
            extension; ``"pytorch"`` is fairchem's per-system Python loop.
            ``"auto"`` (default) reads ``NVALCHEMI_UMA_MOE_LAYER_TYPE`` (unset =
            ``"auto"``) and uses ``"dgl"`` for registered ``uma-*`` checkpoints
            with ``merge_mole=False`` and ``compile=False`` when ``fairchem_cpp``
            is installed, warning and falling back to ``"pytorch"`` when it is
            not; ``NVALCHEMI_UMA_MOE_LAYER_TYPE=dgl`` turns that fallback into
            an error. An explicit ``"dgl"`` applies to any unmerged checkpoint
            and raises without ``fairchem_cpp``. Ignored with
            ``merge_mole=True``, which removes the MoLE layers. Note that
            fairchem's per-dataset output head always uses ``"pytorch"``
            (3 small layers on uma-s-1p2). The resolved choice is
            :attr:`moe_layer_type` on the returned wrapper. A
            ``backbone.moe_layer_type`` in ``overrides`` counts as an explicit
            request: it must agree with an explicit ``moe_layer_type``, goes
            through the same checks, and is replaced in the (copied) overrides
            by the resolved value.

        Returns
        -------
        UMAWrapper
            A wrapper pinned to ``task_name`` over the loaded predict unit.

        Raises
        ------
        ValueError
            If ``name_or_path`` is neither a registered model name nor a local
            file path, or ``moe_layer_type`` conflicts with ``overrides``.
        ImportError
            If ``"dgl"`` is required but ``fairchem_cpp`` is not importable.
        RuntimeError
            If ``"dgl"`` was resolved but the loaded model has no ``MOLEDGL``
            layer (the override did not reach the backbone).
        """
        import os as _os

        from fairchem.core.calculate import pretrained_mlip  # noqa: PLC0415
        from fairchem.core.units.mlip_unit import load_predict_unit  # noqa: PLC0415

        if task_name == "omol":
            from fairchem.core.units.mlip_unit.api.inference import (  # noqa: PLC0415
                guess_inference_settings,
            )

            settings = (
                guess_inference_settings(inference_settings)
                if isinstance(inference_settings, str)
                else inference_settings
            )
            inference_settings = copy.copy(settings)
            inference_settings.predict_untrained_stress = set(
                inference_settings.predict_untrained_stress
            ) | {"omol"}

        if isinstance(device, torch.device):
            device = device.type
        inference_settings = _resolve_inference_settings(inference_settings)

        name_str = str(name_or_path)
        user_moe = ((overrides or {}).get("backbone") or {}).get("moe_layer_type")
        if user_moe is not None and moe_layer_type not in ("auto", user_moe):
            raise ValueError(
                f"moe_layer_type={moe_layer_type!r} conflicts with "
                f"overrides['backbone']['moe_layer_type']={user_moe!r}"
            )
        # An override is an explicit request and gets the same safety checks
        # (merge_mole, activation checkpointing, a missing fairchem_cpp).
        resolved_moe = _resolve_moe_layer_type(
            moe_layer_type if user_moe is None else str(user_moe),
            inference_settings,
            is_uma_name=name_str in pretrained_mlip.available_models
            and name_str.startswith("uma"),
        )
        if resolved_moe == "dgl" or user_moe is not None:
            # Copy, never mutate the caller's dict; fairchem merges these
            # keys into the checkpoint's backbone config.
            overrides = dict(overrides or {})
            overrides["backbone"] = {
                **(overrides.get("backbone") or {}),
                "moe_layer_type": resolved_moe,
            }

        if name_str in pretrained_mlip.available_models:
            predict_unit = pretrained_mlip.get_predict_unit(
                name_str,
                inference_settings=inference_settings,
                overrides=overrides,
                device=device,
            )
        elif _os.path.isfile(name_str):
            predict_unit = load_predict_unit(
                name_str,
                inference_settings=inference_settings,
                overrides=overrides,
                device=device,
            )
        else:
            raise ValueError(
                f"{name_str!r} is neither a registered model name nor a "
                f"local file path. Known names: "
                f"{sorted(pretrained_mlip.available_models)}"
            )
        wrapper = cls(predict_unit, task_name=task_name, train=train)
        if resolved_moe == "dgl" and "MOLEDGL" not in wrapper.mole_layer_counts:
            raise RuntimeError(
                "moe_layer_type 'dgl' was requested but the loaded model has no "
                f"MOLEDGL layer (MoLE layers: {wrapper.mole_layer_counts})"
            )
        return wrapper

    def _extract_cutoff(self) -> float:
        """Pull the radial cutoff from the loaded backbone.

        UMA's ASE calculator uses a 6.0 Å radius when external graph
        generation is enabled; the inference-settings default is 6.0.
        Prefer the backbone's own ``r_max`` attribute when present.
        """
        backbone = getattr(self.predict_unit.model.module, "backbone", None)
        if backbone is not None:
            r_max = getattr(backbone, "r_max", None)
            if r_max is not None:
                return float(r_max.item() if hasattr(r_max, "item") else r_max)
            cutoff = getattr(backbone, "cutoff", None)
            if cutoff is not None:
                return float(cutoff)
        return 6.0

    # ------------------------------------------------------------------
    # BaseModelMixin contract
    # ------------------------------------------------------------------

    @property
    def cutoff(self) -> float:
        """Radial cutoff (Å) for neighbor-list construction."""
        return self._cutoff

    @property
    def moe_layer_type(self) -> str | None:
        """MoLE implementation the backbone was built with.

        ``"dgl"`` (``fairchem_cpp`` segment_mm) if any ``MOLEDGL`` layer was
        built, ``"pytorch"`` if only fairchem's ``MOLE`` loop, ``None`` for a
        checkpoint without MoLE layers. Read from the layers at construction;
        with ``merge_mole=True`` fairchem folds them into plain linears on the
        first call, so this then names the layers that were merged, not ones
        that run.
        """
        if "MOLEDGL" in self.mole_layer_counts:
            return "dgl"
        return "pytorch" if self.mole_layer_counts else None

    def distribution_spec(self, strategy: Any = None) -> Any:
        """MLIPSpec for UMA under domain decomposition.

        Each rank computes a full forward over its ``owned + ghost`` atoms on plain
        tensors; DD happens only at the boundaries: per-block ghost-row feature
        refresh, owned-only + all-reduce per-system energy reduction, and
        forces/stress through fairchem's autograd (ghost contributions routed to
        owners in consolidation). Nothing is sharded (``shard_fields`` is empty);
        the spec carries the fixed-shape-caps :class:`_UMAGraphPadder`.

        Returns
        -------
        MLIPSpec
            The memoized halo spec: boundary adapters, empty ``shard_fields``, and
            a :class:`CompilePolicy` carrying the graph padder.
        """
        from nvalchemi.distributed.config import StrategyKind  # noqa: PLC0415

        # Config-selected graph-parallel strategy. GRAPH_PARTITION → node-partition
        # (owned node slice, per-layer node-feature all-gather; its own minimal
        # adapter set). Cached separately from halo.
        partition = strategy == StrategyKind.GRAPH_PARTITION
        cache_attr = "_dist_spec_gp_part_cache" if partition else "_dist_spec_cache"
        cached = getattr(self, cache_attr, None)
        if cached is not None:
            return cached

        import dataclasses  # noqa: PLC0415

        from fairchem.core.models.uma.escn_md import (  # noqa: PLC0415
            eSCNMDBackbone,
        )
        from fairchem.core.models.uma.escn_md_block import (  # noqa: PLC0415
            Edgewise,
            eSCNMD_Block,
        )
        from fairchem.core.models.uma.escn_moe import (  # noqa: PLC0415
            eSCNMDMoeBackbone,
        )
        from fairchem.core.models.uma.nn.embedding import (  # noqa: PLC0415
            EdgeDegreeEmbedding,
        )
        from fairchem.core.modules.normalization.element_references import (  # noqa: PLC0415
            ElementReferences,
        )

        from nvalchemi.distributed.spec import (  # noqa: PLC0415
            SPEC_UMA_HALO,
            MethodAdapter,
            PythonAdapter,
        )

        # MoLE composition-consistency guard: fairchem histograms atoms to check
        # the (merged-)MoLE composition; under caps the dead rows would drift it.
        # fairchem <=2.19 exposes ``eSCNMDBackbone._get_composition_info``; 2.21
        # replaced it with ``eSCNMDMoeBackbone._get_merged_mole_consistency_info``
        # (merge_mole path only). Patch whichever the installed version has.
        if hasattr(eSCNMDBackbone, "_get_composition_info"):
            mole_consistency: tuple = (
                MethodAdapter(
                    eSCNMDBackbone,
                    "_get_composition_info",
                    _distributed_get_composition_info,
                ),
            )
        elif hasattr(eSCNMDMoeBackbone, "_get_merged_mole_consistency_info"):
            mole_consistency = (
                MethodAdapter(
                    eSCNMDMoeBackbone,
                    "_get_merged_mole_consistency_info",
                    _distributed_merged_mole_consistency_info,
                ),
            )
        else:
            mole_consistency = ()

        helpers = (
            # Per-block neighbor-row refresh of the input node features.
            MethodAdapter(eSCNMD_Block, "forward", _distributed_escn_block_forward),
            # Edge→node aggregation recombine: identity under the refresh-only
            # halo policy (owned-complete), all-reduce under graph-replicate.
            MethodAdapter(Edgewise, "forward", _distributed_edgewise_fold),
            # Pre-block edge-degree seed embedding: same recombine (its output is
            # ``x + edge_sum``, so fold only the edge sum, re-add the residual).
            MethodAdapter(
                EdgeDegreeEmbedding, "forward", _distributed_edge_degree_fold
            ),
            # Owned-only + all_reduce per-system energy reduction.
            # reduce_node_to_system is re-exported under two modules (the
            # ``escn_md`` binding is used by the stress heads), so patch both.
            PythonAdapter(
                module_path="fairchem.core.models.uma.outputs",
                attr_name="reduce_node_to_system",
                replacement=_distributed_reduce_node_to_system,
            ),
            PythonAdapter(
                module_path="fairchem.core.models.uma.escn_md",
                attr_name="reduce_node_to_system",
                replacement=_distributed_reduce_node_to_system,
            ),
            # Element-reference undo: sum refs over owned atoms only + all_reduce
            # (the owned-only model energy would otherwise be over-counted).
            MethodAdapter(ElementReferences, "undo_refs", _distributed_undo_refs),
            # UMA 1.2+ per-layer charge/spin channel balancing: owned-only
            # per-system sums + all-reduce (fairchem's sum would include ghosts).
            PythonAdapter(
                module_path="fairchem.core.models.uma.escn_md",
                attr_name="balance_channels_batched",
                replacement=_distributed_balance_channels_batched,
            ),
            # MoLE composition-consistency guard (version-selected above): histogram
            # the real atoms only so dead caps atoms don't drift the composition.
            *mole_consistency,
            # MoLE expert-coefficient gating: average the composition embedding
            # over global owned real atoms (drop ghost + dead caps rows) so the
            # mixing coefficients match the single-process model.
            MethodAdapter(
                eSCNMDMoeBackbone,
                "set_MOLE_coefficients",
                _distributed_set_mole_coefficients,
            ),
        )
        # Halo preset + boundary helpers only (no custom_ops). Stress is a
        # per-rank partial virial summed across the mesh in consolidation.
        from nvalchemi.distributed.spec import (  # noqa: PLC0415
            CompilePolicy,
            OutputKind,
            OutputSpec,
            Reduce,
        )

        # The fixed-shape-caps padder rides CompilePolicy.graph_padder; it pads the
        # fairchem graph built inside adapt_input.
        backbone = self.predict_unit.model.module.backbone
        from nvalchemi.distributed._core.storage_policy import (  # noqa: PLC0415
            RefreshOnlyHaloPolicy,
        )

        spec = dataclasses.replace(
            SPEC_UMA_HALO,
            distribution=dataclasses.replace(
                SPEC_UMA_HALO.distribution,
                # UMA's per-block aggregation is owned-complete (ghost shell):
                # refresh-only, no per-layer fold. The refresh-only halo policy
                # makes ``scatter_to_owners`` the identity, so the block adapter's
                # policy-agnostic sandwich reduces to a pure input refresh here,
                # and swaps to an all-reduce under the graph-parallel policy.
                policy=RefreshOnlyHaloPolicy(scatter_mode="local"),
                adapters=helpers,
                shard_fields=(),
            ),
            outputs={
                "stress": OutputSpec(
                    kind=OutputKind.PER_GRAPH, reduce=Reduce.ALL_REDUCE
                )
            },
            compile=CompilePolicy(graph_padder=_UMAGraphPadder(backbone)),
        )
        if partition:
            # Node-partition: each rank runs the backbone on its owned atom block.
            # This needs its OWN minimal adapter set, NOT the halo helpers — the
            # block-input refresh would all-gather (un-partitioning the node-wise
            # work) and the per-layer folds would double-reduce. Drop them by
            # clearing ``custom_ops`` / ``third_party_helpers`` (the halo spec
            # already lowered ``helpers`` onto them) and lower only the partition
            # adapters: slice the node-wise work + owned-receiver edges
            # (``_generate_graph``), all-gather node features for the conv
            # (``Edgewise``; reduce-scatter adjoint), and reduce energy/refs as
            # LOCAL owned partials. MoLE stays stock — the replicated full atomic
            # numbers are the true global composition. Forces/energy are
            # consolidated by the framework's node-partition internal path
            # (owned-only, cross-rank SUM, no ``/world``).
            from nvalchemi.distributed._core.storage_policy import (  # noqa: PLC0415
                GraphParallelPolicy,
            )

            partition_helpers = (
                MethodAdapter(
                    eSCNMDBackbone, "_generate_graph", _distributed_partition_graph
                ),
                MethodAdapter(Edgewise, "forward", _distributed_edgewise_gather),
                PythonAdapter(
                    module_path="fairchem.core.models.uma.outputs",
                    attr_name="reduce_node_to_system",
                    replacement=_distributed_reduce_node_to_system,
                ),
                PythonAdapter(
                    module_path="fairchem.core.models.uma.escn_md",
                    attr_name="reduce_node_to_system",
                    replacement=_distributed_reduce_node_to_system,
                ),
                MethodAdapter(ElementReferences, "undo_refs", _distributed_undo_refs),
                # UMA 1.2+ per-layer charge/spin channel balancing: owned-only
                # per-system sums + all-reduce (fairchem's sum would include ghosts).
                PythonAdapter(
                    module_path="fairchem.core.models.uma.escn_md",
                    attr_name="balance_channels_batched",
                    replacement=_distributed_balance_channels_batched,
                ),
            )
            spec = dataclasses.replace(
                spec,
                distribution=dataclasses.replace(
                    spec.distribution,
                    policy=GraphParallelPolicy(),
                    custom_ops=(),
                    third_party_helpers=(),
                    adapters=partition_helpers,
                ),
            )
        setattr(self, cache_attr, spec)
        return spec

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        """Shape of the per-node backbone embedding.

        eSCN-MD (and eSEN) backbones produce ``[N, (lmax+1)^2, sphere_channels]``,
        read off the backbone's ``sph_feature_size`` / ``sphere_channels`` attrs.

        Returns
        -------
        dict[str, tuple[int, ...]]
            ``{"node_embeddings": (sph_feature_size, sphere_channels)}``.

        Raises
        ------
        RuntimeError
            If the predict unit's module exposes no ``backbone``.
        """
        backbone = getattr(self.predict_unit.model.module, "backbone", None)
        if backbone is None:
            raise RuntimeError(
                "predict_unit.model.module has no .backbone attribute — "
                "embedding_shapes cannot be inferred."
            )
        sph = int(getattr(backbone, "sph_feature_size"))
        ch = int(getattr(backbone, "sphere_channels"))
        return {"node_embeddings": (sph, ch)}

    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:
        """Run the backbone only and attach node embeddings.

        UMA/eSEN backbones return ``{"embedding": [N, sph, ch], "batch": [N]}``;
        the embedding is attached as a node property so pipelines can consume it
        without re-running the heads.

        Parameters
        ----------
        data : AtomicData | Batch
            The input system; an ``AtomicData`` is promoted to a ``Batch``.
        **kwargs
            Forwarded to :meth:`adapt_input`.

        Returns
        -------
        AtomicData | Batch
            *data*, with ``node_embeddings`` ``[N, sph, ch]`` attached when the
            backbone returns an embedding.
        """
        if isinstance(data, AtomicData):
            data = Batch.from_data_list([data])

        fc_data = self.adapt_input(data, **kwargs)
        fc_data = fc_data.to(next(self.predict_unit.model.parameters()).device)
        backbone = self.predict_unit.model.module.backbone
        with torch.no_grad():
            out = backbone(fc_data)
        if "embedding" in out:
            data.add_key("node_embeddings", [out["embedding"]], level="node")
        return data

    # ------------------------------------------------------------------
    # adapt_input / adapt_output
    # ------------------------------------------------------------------

    def adapt_input(self, data: AtomicData | Batch, **kwargs: Any) -> Any:
        """Convert an nvalchemi ``AtomicData`` / ``Batch`` to a fairchem graph.

        Tensor-native (no ASE round trip): tensors stay on
        ``data.positions.device``, preserving GPU residency and autograd.
        ``edge_index`` is left empty ``(2, 0)`` so fairchem's ``MLIPPredictUnit``
        rebuilds the graph internally, matching the default ``FAIRChemCalculator``
        path (``r_edges=False``). For OMol, missing cell and PBC mean a
        nonperiodic molecule; when a cell is supplied without PBC, PBC defaults
        to periodic. Other tasks default missing PBC to periodic. As in
        ``FAIRChemCalculator``, zero vectors of a supplied cell are completed
        with unit vectors (so 1D and 2D systems have a valid cell) and positions are
        folded into the cell along periodic directions; ``data.positions`` is
        not modified. Charge/spin default per the ASE-calculator convention
        (per-system LongTensors; OMol spin defaults to the closed-shell singlet,
        while other tasks default to 0) unless provided on the batch.

        Parameters
        ----------
        data : AtomicData | Batch
            The input system; an ``AtomicData`` is promoted to a single-graph
            ``Batch``.
        **kwargs
            Unused; accepted for interface compatibility.

        Returns
        -------
        fairchem.core.datasets.atomic_data.AtomicData
            The fairchem graph: ``pos`` ``[N, 3]``, ``atomic_numbers`` ``[N]``,
            ``cell`` ``[B, 3, 3]``, ``pbc`` ``[B, 3]``, per-system
            ``charge`` / ``spin`` ``[B]``, and empty ``edge_index`` ``[2, 0]``.
        """
        from fairchem.core.datasets.atomic_data import (  # noqa: PLC0415
            AtomicData as FCAtomicData,
        )

        if isinstance(data, AtomicData):
            data = Batch.from_data_list([data])

        device = data.positions.device
        target_dtype = self.predict_unit.inference_settings.base_precision_dtype

        # Nothing is sharded: under DD every input arrives plain (owned+ghost) and
        # fairchem's GNN never sees a ShardTensor.
        pos = data.positions.to(target_dtype)
        atomic_numbers = data.atomic_numbers.to(torch.long)
        batch_idx = data.batch_idx.to(torch.long)
        n_systems = int(data.num_graphs)
        total_atoms = pos.shape[0]

        # Per-system atom counts — precomputed on the batch.
        natoms = data.num_nodes_per_graph.to(torch.long)

        # Batch already shapes cell/pbc as (B, 3, 3) / (B, 3) — just cast.
        cell = getattr(data, "cell", None)
        has_cell = cell is not None
        if cell is None:
            cell = torch.zeros(n_systems, 3, 3, dtype=target_dtype, device=device)
        else:
            # Zero lattice vectors (1D/2D slabs) make the cell singular; complete
            # them as fairchem's ``from_ase`` does.
            cell = _complete_cell(cell.to(target_dtype).reshape(n_systems, 3, 3))

        pbc = getattr(data, "pbc", None)
        if pbc is None:
            pbc_default = self.task_name != "omol" or has_cell
            pbc = torch.full(
                (n_systems, 3), pbc_default, dtype=torch.bool, device=device
            )
        else:
            pbc = pbc.to(torch.bool)

        # fairchem's graph builder scans only nearby images, so it needs wrapped
        # positions; MD keeps them continuous. Fold a copy; ``data`` is untouched.
        if has_cell:
            pos = _fold_into_cell(pos, cell, pbc, batch_idx)

        # charge/spin: the typed AtomicData fields are float (B, 1); fairchem
        # wants per-system long (B,), so flatten + cast (also handles raw (B,)).
        charge = getattr(data, "charge", None)
        if charge is None:
            charge = torch.zeros(n_systems, dtype=torch.long, device=device)
        else:
            charge = charge.to(torch.long).reshape(n_systems)

        spin = getattr(data, "spin", None)
        if spin is None:
            # spin is the multiplicity (used by the OMol head); default to the
            # closed-shell singlet (1), matching FAIRChemCalculator. Other task
            # heads ignore spin and default to 0.
            spin_default = 1 if self.task_name == "omol" else 0
            spin = torch.full(
                (n_systems,), spin_default, dtype=torch.long, device=device
            )
        else:
            spin = spin.to(torch.long).reshape(n_systems)

        # Empty edges — predict_unit rebuilds the graph internally.
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        cell_offsets = torch.empty((0, 3), dtype=target_dtype, device=device)
        nedges = torch.zeros(n_systems, dtype=torch.long, device=device)

        fixed = torch.zeros(total_atoms, dtype=torch.long, device=device)

        # fairchem tags = nvalchemi atom_categories (sub-surface/surface/
        # adsorbate for OC20/ODAC); defaults to zeros when unset.
        cats = getattr(data, "atom_categories", None)
        if cats is None:
            tags = torch.zeros(total_atoms, dtype=torch.long, device=device)
        else:
            tags = cats.to(torch.long).reshape(total_atoms)

        return FCAtomicData(
            pos=pos,
            atomic_numbers=atomic_numbers,
            cell=cell,
            pbc=pbc,
            natoms=natoms,
            edge_index=edge_index,
            cell_offsets=cell_offsets,
            nedges=nedges,
            charge=charge,
            spin=spin,
            fixed=fixed,
            tags=tags,
            batch=batch_idx,
            sid=[""] * n_systems,
            dataset=[self.task_name] * n_systems,
        )

    def adapt_output(
        self, raw: dict, data: AtomicData | Batch | None = None
    ) -> ModelOutputs:
        """Map fairchem's prediction dict to nvalchemi's output keys.

        Parameters
        ----------
        raw : dict
            fairchem's prediction dict: ``"energy"`` (per-system), ``"forces"``
            (per-atom ``[N, 3]``), and optionally ``"stress"`` (per-system).
        data : AtomicData | Batch | None, optional
            The original input system. Cell-less OMol inputs omit stress. If
            ``data`` is omitted, raw stress follows the usual shape and dtype
            handling.

        Returns
        -------
        ModelOutputs
            The active subset of ``energy`` ``[B, 1]``, ``forces`` ``[N, 3]``, and
            ``stress`` ``[B, 3, 3]``. Stress is converted to FairChem's configured
            base precision.
        """
        out: dict[str, torch.Tensor] = {}
        active = self.model_config.active_outputs
        target_dtype = self.predict_unit.inference_settings.base_precision_dtype

        if "energy" in active:
            energy = raw["energy"]
            # fairchem returns energy in fp64; cast to base precision so all
            # outputs share one dtype.
            energy = energy.to(target_dtype)
            # Ensure per-system 2D shape (n_graphs, 1).
            if energy.dim() == 1:
                energy = energy.unsqueeze(-1)
            out["energy"] = energy
        if "forces" in active:
            out["forces"] = raw["forces"]
        if "stress" in active and "stress" in raw and not self._cellless_omol(data):
            stress = raw["stress"]
            if stress.dim() == 2 and stress.shape[-1] == 9:
                # fairchem sometimes flattens stress; reshape to (n, 3, 3).
                stress = stress.reshape(-1, 3, 3)
            out["stress"] = stress.to(target_dtype)

        return out

    # ------------------------------------------------------------------
    # derivative gating
    # ------------------------------------------------------------------

    def _fairchem_model(self) -> Any:
        """Return fairchem's inner hydra model (the ``.module`` of the unit's model)."""
        return getattr(getattr(self.predict_unit, "model", None), "module", None)

    def _regress_configs(self) -> list[Any]:
        """Return every live ``regress_config`` object the heads read.

        Each head keeps its own reference, and a MoLE merge on the first call can
        swap in a new backbone, so flags are set on all of them, not one captured
        at construction.
        """
        inner = self._fairchem_model()
        candidates = [getattr(getattr(inner, "backbone", None), "regress_config", None)]
        heads = getattr(inner, "output_heads", None)
        if heads is not None:
            candidates += [
                getattr(head, "regress_config", None) for head in heads.values()
            ]
        unique: dict[int, Any] = {}
        for config in candidates:
            if config is not None:
                unique.setdefault(id(config), config)
        return list(unique.values())

    def _snapshot_derivative_tables(self) -> _DerivativeTables | None:
        """Capture the as-loaded task tables, or ``None`` if gating is unsupported.

        Unsupported means the fairchem layout is not the one gating was written
        against, or the checkpoint predicts forces or stress directly (a separate
        head ``regress_config`` does not switch off); the wrapper then computes
        every derivative and filters on output, as before gating existed.

        Gating is undone after every call (see ``_gated_derivatives``), so the
        unit is always as-loaded when another wrapper takes its snapshot.
        """
        inner = self._fairchem_model()
        tasks = getattr(inner, "_tasks", None)
        dataset_to_tasks = getattr(inner, "_dataset_to_tasks", None)
        configs = self._regress_configs()
        if (
            not configs
            or not isinstance(tasks, dict)
            or not isinstance(dataset_to_tasks, dict)
        ):
            return None
        if any(
            getattr(config, "direct_forces", False)
            or getattr(config, "direct_stress", False)
            for config in configs
        ):
            return None
        return _DerivativeTables(
            tasks=dict(tasks),
            dataset_to_tasks={
                name: list(task_list) for name, task_list in dataset_to_tasks.items()
            },
            forces=any(bool(getattr(config, "forces", False)) for config in configs),
            stress=any(bool(getattr(config, "stress", False)) for config in configs),
        )

    def _cellless_omol(self, data: AtomicData | Batch | None) -> bool:
        """Whether *data* is an OMol molecule without a cell (no stress is returned)."""
        return (
            self.task_name == "omol"
            and data is not None
            and getattr(data, "cell", None) is None
        )

    @contextlib.contextmanager
    def _gated_derivatives(
        self, data: AtomicData | Batch | None = None
    ) -> Iterator[None]:
        """Compute only the derivatives ``active_outputs`` asks for, for one call.

        Dropping forces and stress removes the autograd backward pass entirely --
        what a Monte Carlo step, which only reads energies, would otherwise pay
        and discard. Stress is derived together with forces, so asking for
        stress keeps forces on. The predict unit is restored to its as-loaded
        derivatives on exit, so anything else sharing it (another wrapper, a
        ``FAIRChemCalculator``) is unaffected. Gating and restoring only set
        flags and rebuild two small tables, negligible next to the forward pass;
        under ``torch.compile`` the graph sees the same gated flags every call,
        so restoring between calls does not recompile.
        """
        tables = self._derivative_tables
        active = self.model_config.active_outputs
        if tables is None:
            producible = {"forces", "stress"} & set(self.model_config.outputs)
            if self._cellless_omol(data):
                producible.discard("stress")
            if producible - set(active) and not self._warned_ungated:
                warnings.warn(
                    "UMAWrapper cannot skip forces/stress for this predict unit (unrecognized "
                    "fairchem layout or direct-force checkpoint); they are computed and discarded.",
                    UserWarning,
                    stacklevel=4,
                )
                self._warned_ungated = True
            yield
            return
        want_stress = tables.stress and "stress" in active
        want_forces = tables.forces and ("forces" in active or want_stress)
        if (want_forces, want_stress) == (tables.forces, tables.stress):
            yield
            return
        self._apply_derivatives(tables, want_forces, want_stress)
        try:
            yield
        finally:
            self._apply_derivatives(tables, tables.forces, tables.stress)

    def _apply_derivatives(
        self, tables: _DerivativeTables, forces: bool, stress: bool
    ) -> None:
        """Set every head's derivative flags and rebuild the task tables to match.

        Applied to the live model each time, since fairchem can swap model
        internals mid-run (2.22's merge_mole fallback rebuilds an unmerged
        model after the first composition change).
        """
        configs = self._regress_configs()
        for config in configs:
            config.forces = forces
            config.stress = stress
        produced = {"forces"} if forces else set()
        if stress:
            produced.add("stress")
        if any(getattr(config, "hessian", False) for config in configs):
            produced.add("hessian")  # hessians are not gated; keep their tasks

        def keep(task: Any) -> bool:
            prop = getattr(task, "property", None)
            return prop not in _DERIVATIVE_PROPERTIES or prop in produced

        # Rebuild both tables from the snapshot, in place: other fairchem objects
        # hold references to these same dict/list objects.
        inner = self._fairchem_model()
        live_tasks, dataset_to_tasks = inner._tasks, inner._dataset_to_tasks
        live_tasks.clear()
        live_tasks.update(
            {name: task for name, task in tables.tasks.items() if keep(task)}
        )
        for name, task_list in tables.dataset_to_tasks.items():
            dataset_to_tasks.setdefault(name, [])[:] = [
                task for task in task_list if keep(task)
            ]

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(self, data: AtomicData | Batch, **kwargs: Any) -> ModelOutputs:
        """Run the UMA predict unit on ``data``.

        Pipeline: ``adapt_input`` -> ``MLIPPredictUnit.predict`` -> ``adapt_output``.
        Derivatives absent from ``model_config.active_outputs`` are not computed:
        ``active_outputs={"energy"}`` skips the forces/stress autograd backward
        (see ``_gated_derivatives``).
        The single distribution touchpoint is ``ctx.maybe_pad_graph``, which under
        compiled domain decomposition pads the fairchem graph to stable per-rank
        shapes (a no-op single-process). The two blocks below handle fairchem's own
        compile requirements: moving the first-call MoLE merge to the requested
        device, and forcing static shapes when graph padding is active. Without
        graph padding, FairChem retains its dynamic compilation behavior.

        Parameters
        ----------
        data : AtomicData | Batch
            Input structure(s); promoted to a ``Batch`` by ``adapt_input``.

        Returns
        -------
        ModelOutputs
            ``energy`` (per system) plus ``forces`` / ``stress`` per
            ``model_config.active_outputs``.
        """
        dd_context = current_dd_context()
        fc_data = dd_context.maybe_pad_graph(self.adapt_input(data, **kwargs))

        settings = getattr(self.predict_unit, "inference_settings", None)
        first_call = not getattr(self.predict_unit, "lazy_model_intialized", True)
        compiling = settings is not None and getattr(settings, "compile", False)
        if (
            first_call
            and settings is not None
            and (getattr(settings, "merge_mole", False) or compiling)
        ):
            # Fairchem prepares MoLE before its normal device move. Move both the
            # model and first input now so routing and distributed reductions run
            # on the requested device instead of mixing CPU and CUDA tensors.
            self.predict_unit.move_to_device()
            fc_data = fc_data.to(self.predict_unit.device)
        static_cm = (
            force_compile_static()
            if first_call and compiling and dd_context.graph_padder is not None
            else contextlib.nullcontext()
        )
        with static_cm, self._gated_derivatives(data):
            raw = self.predict_unit.predict(fc_data, undo_element_references=True)
        return self.adapt_output(raw, data=data)
