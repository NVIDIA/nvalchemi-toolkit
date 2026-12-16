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
UMA Hybrid SGC-NPT Simulation
=============================

Alternates semi-grand-canonical Monte Carlo (SGC) transmutations with isotropic
NPT molecular dynamics on a binary alloy, using :class:`~nvalchemi.hybrid.HybridMCMD`
and the UMA machine-learned potential. The alloy, its chemical potentials and
the thermodynamic state are plain inputs, so the same script applies to any
binary system UMA covers.

The script is set up the way production runs should be, for speed:

* **One batch, many walkers.** Every walker is an independent Markov chain with
  its own chemical-potential difference; all of them share each model call.
  ``SGC`` and ``NPT`` take one temperature, pressure and chemical potential per
  walker.
* **A measured batch width.** On CUDA,
  :class:`~nvalchemi.scheduling.SimulationBatchPlanner` profiles this exact
  workload at a few widths and picks the smallest one near peak throughput
  that leaves memory headroom; the walkers then run in waves of that width.
* **Energy-only MC.** ``mc_energy_only=True`` makes every MC trial request the
  energy alone, so UMA skips the forces/stress backward pass; MD gets its
  outputs back for its own blocks.
* **Unmerged mixture of experts on the fairchem_cpp extension.** Composition
  changes at every accepted move, so UMA's mixture-of-experts layers cannot be
  merged (``merge_mole=false``). The fairchem presets cannot express this; the
  ``key=value`` settings string can. With ``moe_layer_type="auto"`` the
  unmerged layers run on fairchem's ``fairchem_cpp`` ``segment_mm`` CUDA
  extension (fairchem's ``"dgl"``) when it is installed, instead of a Python
  loop over systems; use ``"dgl"`` to make a missing extension an error.

Install the UMA environment and authenticate with Hugging Face::

    UV_PROJECT_ENVIRONMENT=.venv-uma uv sync --extra uma-cu12 --extra ase --no-group build
    # or, with pip:  pip install 'nvalchemi-toolkit[uma-cu12,ase]'
    hf auth login  # or export HF_TOKEN

``fairchem_cpp`` is not on PyPI: build it from fairchem's ``fairchem_cpp``
branch (see the UMA section of the models user guide). Without it the example
still runs, on the slower loop, with a warning.

This is a short API example, not a converged calculation: production runs
need equilibration, longer blocks and chemical potentials centred on a
calibrated value for the potential (for example from pure-element runs).
"""

from __future__ import annotations

import sys
import time

import torch
from ase.build import bulk
from ase.data import atomic_numbers

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import KB_EV
from nvalchemi.dynamics.integrators.npt import NPT
from nvalchemi.hybrid import HybridMCMD
from nvalchemi.mc import SGC
from nvalchemi.models.uma import UMAWrapper
from nvalchemi.scheduling import SimulationBatchPlanner

# %%
# Simulation input
# ----------------

# Model. SGC changes the composition every step: no MoLE merge, and no compile
# (MD changes the graph every step, and the extension is untested under it).
CHECKPOINT = "uma-s-1p2"
TASK = "omat"
INFERENCE_SETTINGS = (
    "compile=false,merge_mole=false,tf32=true,activation_checkpointing=false"
)
MOE_LAYER_TYPE = "auto"  # "dgl" to require fairchem_cpp, "pytorch" for the loop
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Alloy: species A on an ASE crystal, a fraction of sites turned to species B.
SPECIES_A, SPECIES_B = "Cu", "Ni"
CRYSTAL_STRUCTURE = "fcc"
SUPERCELL_REPEATS = (3, 3, 3)  # 108 atoms in the conventional fcc cell
INITIAL_B_FRACTION = 0.5

# Thermodynamic state. One walker per chemical-potential difference
# mu_B - mu_A (eV). These values are illustrative: centre them on a calibrated
# mu_B - mu_A for the potential, or every walker runs to a pure end member.
TEMPERATURE_K = 1200.0
PRESSURE_EV_PER_A3 = 1.01325 / 1.602176634e6  # 1 atm
DELTA_MU_EV = (-0.30, -0.15, 0.0, 0.15, 0.30, 0.45)

# Hybrid protocol: MC trials per walker, then MD steps, per block.
MC_STEPS_PER_BLOCK = 20
MD_STEPS_PER_BLOCK = 20
N_BLOCKS = 10
DT_FS = 2.0
THERMOSTAT_TIME_FS = 100.0
BAROSTAT_TIME_FS = 1000.0
SEED = 2026

# Batch width: profiled on CUDA; the manual width is the CPU fallback.
BATCH_WIDTH_CANDIDATES = (1, 2, 4, 8)
MANUAL_BATCH_WIDTH = 2

# %%
# Load UMA once
# -------------
# The checkpoint is gated on Hugging Face; without access the example exits
# early with the setup hint. MC and MD share this one model object.

try:
    model = UMAWrapper.from_checkpoint(
        CHECKPOINT,
        task_name=TASK,
        device=str(DEVICE),
        inference_settings=INFERENCE_SETTINGS,
        moe_layer_type=MOE_LAYER_TYPE,
    )
except Exception as exc:  # noqa: BLE001
    sys.exit(
        f"Could not load UMA ({exc}). Install 'nvalchemi-toolkit[uma]', request "
        "access to the gated 'facebook/UMA' repo, and authenticate via "
        "'hf auth login' or HF_TOKEN."
    )
print(
    f"UMA mixture-of-experts layers: {model.moe_layer_type} ({model.mole_layer_counts})"
)

# %%
# Walkers and the hybrid workload
# -------------------------------
# Each walker starts from its own random arrangement and a Maxwell-Boltzmann
# velocity draw with zero centre-of-mass momentum. The MC samplers keep that
# momentum zero: swapped atoms trade velocities, and a transmuted atom's
# momentum change is removed from its system.

template = bulk(SPECIES_A, CRYSTAL_STRUCTURE, cubic=True) * SUPERCELL_REPEATS
number_a, number_b = atomic_numbers[SPECIES_A], atomic_numbers[SPECIES_B]


def make_walker(seed: int) -> AtomicData:
    """One randomly arranged alloy cell with thermal velocities."""
    data = AtomicData.from_atoms(template, device=DEVICE)
    n_atoms = data.num_nodes
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    order = torch.randperm(n_atoms, device=DEVICE, generator=generator)
    numbers = torch.full_like(data.atomic_numbers, number_a)
    numbers[order[: round(INITIAL_B_FRACTION * n_atoms)]] = number_b
    data.atomic_numbers = numbers
    data.atomic_masses = None
    data.use_default_masses()
    mass = data.atomic_masses[:, None]
    velocities = torch.randn(
        (n_atoms, 3), device=DEVICE, generator=generator
    ) * torch.sqrt(KB_EV * TEMPERATURE_K / mass)
    data.velocities = velocities - (mass * velocities).sum(0) / mass.sum()
    data.forces = torch.zeros_like(data.positions)
    data.energy = torch.zeros(1, 1, device=DEVICE)
    data.stress = torch.zeros(1, 3, 3, device=DEVICE)
    return data


def make_workload(delta_mu: list[float], seeds: list[int]) -> tuple[HybridMCMD, Batch]:
    """One batch of walkers, one per ``delta_mu`` value, and its hybrid runner."""
    width = len(delta_mu)
    temperature = torch.full((width,), TEMPERATURE_K, device=DEVICE)
    sgc = SGC(
        model=model,
        temperature=temperature,
        species=[number_a, number_b],
        chemical_potentials={
            number_a: torch.zeros(width, device=DEVICE),
            number_b: torch.tensor(delta_mu, device=DEVICE),
        },
        random_seed=seeds[0],
    )
    npt = NPT(
        model=model,
        dt=DT_FS,
        temperature=temperature,
        pressure=torch.full((width,), PRESSURE_EV_PER_A3, device=DEVICE),
        thermostat_time=THERMOSTAT_TIME_FS,
        barostat_time=BAROSTAT_TIME_FS,
        pressure_coupling="isotropic",
    )
    hybrid = HybridMCMD(
        mc=sgc,
        md=npt,
        mc_steps=MC_STEPS_PER_BLOCK,
        md_steps=MD_STEPS_PER_BLOCK,
        mc_energy_only=True,
    )
    return hybrid, Batch.from_data_list([make_walker(seed) for seed in seeds])


# %%
# Choose the batch width by measuring it
# --------------------------------------
# The profile runs the production workload itself, so the width reflects this
# model, structure size and MC/MD block, not a generic memory estimate.

planner = SimulationBatchPlanner(memory_fraction=0.85, throughput_fraction=0.95)
if DEVICE.type == "cuda":
    measurements = planner.profile(
        lambda width, device: make_workload(
            [DELTA_MU_EV[i % len(DELTA_MU_EV)] for i in range(width)],
            [SEED + 1000 + i for i in range(width)],
        ),
        BATCH_WIDTH_CANDIDATES,
        device=DEVICE,
        warmup_blocks=1,
        measured_blocks=2,
    )
    batch_width = planner.recommend_width(
        measurements,
        total_memory_bytes=torch.cuda.get_device_properties(DEVICE).total_memory,
    )
    for m in measurements:
        if m.status == "ok":
            print(
                f"width {m.batch_width:2d}: {m.walker_blocks_per_second:6.2f} "
                f"walker-blocks/s, {m.peak_reserved_bytes / 2**30:5.1f} GiB"
            )
        else:
            print(f"width {m.batch_width:2d}: {m.status}")
else:
    batch_width = MANUAL_BATCH_WIDTH
print(f"Batch width: {batch_width}")

# %%
# Run every walker, in waves of that width
# ----------------------------------------
# ``on_block`` keeps each block's B fraction on the device; it is read back
# once per wave, so the GPU never waits for the host inside the run.

results: dict[float, torch.Tensor] = {}
for wave in planner.assign_runs(
    total_runs=len(DELTA_MU_EV), batch_width=batch_width, gpu_ids=[0]
):
    delta_mu = list(DELTA_MU_EV[wave.start : wave.stop])
    hybrid, batch = make_workload(
        delta_mu, [SEED + i for i in range(wave.start, wave.stop)]
    )
    atoms = batch.num_nodes_per_graph.to(batch.positions.dtype)
    graph = batch.batch_idx.long()
    trace: list[torch.Tensor] = []

    def record(batch: Batch, block: int) -> bool:
        """Store each walker's B fraction after the block (device-side)."""
        is_b = (batch.atomic_numbers == number_b).to(batch.positions.dtype)
        counts = torch.zeros_like(atoms).index_add_(0, graph, is_b)
        trace.append(counts / atoms)
        return False

    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()
    hybrid.run(batch, n_blocks=N_BLOCKS, on_block=record)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - start
    fractions = torch.stack(trace).cpu()  # [n_blocks, walkers]
    for column, value in enumerate(delta_mu):
        results[value] = fractions[:, column]
    print(
        f"wave {wave.wave}: {len(delta_mu)} walkers, {elapsed / N_BLOCKS:.2f} s per "
        f"block, SGC acceptance {hybrid.mc.stats.acceptance:.3f}"
    )

# %%
# Composition against chemical potential
# --------------------------------------
# The mean over the second half of the blocks is a crude estimate; production
# runs equilibrate first and check that the composition has stopped drifting.

print(f"\n{'mu_B - mu_A (eV)':>17}  x_{SPECIES_B} (2nd half)")
for value in DELTA_MU_EV:
    tail = results[value][N_BLOCKS // 2 :]
    print(f"{value:17.2f}  {tail.mean():.3f}")
