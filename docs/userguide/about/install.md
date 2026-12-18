<!-- markdownlint-disable MD025 MD033 MD014 -->

(install_guide)=

# Installation Guide

There are a number of ways to download and setup a Python environment for `nvalchemi-toolkit`,
depending on whether you are a user, a developer, what optional dependencies you would like
to include, what version of CUDA Toolkit is available, and what environment manager you use.

## From PyPI

The most straightforward way to install ALCHEMI Toolkit is via PyPI. Choose
one accelerator stack, then add any compatible optional extras.

<!-- markdownlint-disable MD013 --><!-- raw install-matrix HTML: unbreakable attributes -->
<div class="install-matrix" id="install-matrix">
  <div class="install-matrix-row">
    <div class="install-matrix-heading" id="package-manager-label">Package manager</div>
    <div class="install-matrix-options" role="radiogroup" aria-labelledby="package-manager-label">
      <input class="install-matrix-input" type="radio" name="package-manager" id="package-manager-pip" value="pip" checked>
      <label for="package-manager-pip">Pip</label>
      <input class="install-matrix-input" type="radio" name="package-manager" id="package-manager-uv" value="uv">
      <label for="package-manager-uv">uv</label>
    </div>
  </div>
  <div class="install-matrix-row">
    <div class="install-matrix-heading" id="accelerator-label">Accelerator</div>
    <div class="install-matrix-options" role="radiogroup" aria-labelledby="accelerator-label">
      <input class="install-matrix-input" type="radio" name="accelerator" id="accelerator-none" value="none" checked>
      <label for="accelerator-none">No CUDA</label>
      <input class="install-matrix-input" type="radio" name="accelerator" id="accelerator-cu12" value="cu12">
      <label for="accelerator-cu12">CUDA 12</label>
      <input class="install-matrix-input" type="radio" name="accelerator" id="accelerator-cu13" value="cu13">
      <label for="accelerator-cu13">CUDA 13</label>
    </div>
  </div>
  <div class="install-matrix-row">
    <div class="install-matrix-heading" id="optional-extras-label">Optional extras</div>
    <div class="install-matrix-options" role="group" aria-labelledby="optional-extras-label">
      <input class="install-matrix-input" type="checkbox" name="extra" id="extra-aimnet" value="aimnet">
      <label for="extra-aimnet">AIMNet2</label>
      <input class="install-matrix-input" type="checkbox" name="extra" id="extra-ase" value="ase">
      <label for="extra-ase">ASE</label>
      <input class="install-matrix-input" type="checkbox" name="extra" id="extra-mace" value="mace">
      <label for="extra-mace">MACE</label>
      <input class="install-matrix-input" type="checkbox" name="extra" id="extra-pymatgen" value="pymatgen">
      <label for="extra-pymatgen">pymatgen</label>
      <input class="install-matrix-input" type="checkbox" name="extra" id="extra-tensorboard" value="tensorboard">
      <label for="extra-tensorboard">TensorBoard</label>
      <input class="install-matrix-input" type="checkbox" name="extra" id="extra-uma" value="uma">
      <label for="extra-uma">UMA</label>
    </div>
  </div>
  <div class="install-matrix-output">
    <div class="install-matrix-heading">Run this command</div>
    <div class="install-command">
      <pre><code id="install-command">pip install nvalchemi-toolkit</code></pre>
      <button type="button" id="copy-install-command" aria-label="Copy install command">Copy</button>
    </div>
  </div>
  <p class="install-matrix-note" id="install-matrix-note" aria-live="polite"></p>
</div>
<!-- markdownlint-enable MD013 -->

<noscript>
Install Torch and TorchVision from the PyTorch index first, then
<code>pip install 'nvalchemi-toolkit[cu13,mace]'</code>. See the
<a href="#cuda-wheels-with-pip">CUDA pip commands</a> below.
</noscript>

```{note}
The CUDA extras are mutually exclusive. Use `uma-cu12` or `uma-cu13` instead of
combining `uma` with a standard CUDA extra; the UMA variants keep the UMA and
CUDA environments isolated. UMA remains mutually exclusive with `mace` and, for
source installs, the default `build` dependency group.
```

```{note}
We recommend using `uv` for virtual environment, package management, and
dependency resolution. `uv` can be obtained through their installation
page found [here](https://docs.astral.sh/uv/getting-started/installation/).
Alternative environment managers like `pyenv` can also be used for `pip`
exclusive commands.
```

(cuda-wheels-with-pip)=

### CUDA wheels with pip

With CUDA, install Torch and TorchVision first, then the Toolkit:

```bash
# CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install 'nvalchemi-toolkit[cu12]'

# CUDA 13.0
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install 'nvalchemi-toolkit[cu13]'
```

The Toolkit extras require `torch` and `torchvision` without a CUDA build.
When `pip` is given the PyTorch index and PyPI together, it picks the highest
version from either, so Torch and TorchVision can come from different CUDA
builds, for example `torch` for CUDA 12.6 with a `torchvision` wheel built for
CUDA 13. `pip check` passes, but importing `torchvision` fails. Installing both
from one index first avoids this, and the second command keeps them. Add
optional extras to the second command, for example `[cu12,mace]`.

(uma-cuda-wheels-with-pip)=

UMA needs its own environment because FairChem requires Torch 2.13. Select
that Torch release and the matching TorchVision in the first command:

```bash
# CUDA 12.6 with UMA
pip install 'torch~=2.13.0' 'torchvision~=0.28.0' \
  --index-url https://download.pytorch.org/whl/cu126
pip install 'nvalchemi-toolkit[uma-cu12,ase]'
```

With Python 3.14, add `--no-binary=lmdb` to the second command and provide a
C compiler and Python headers. The prebuilt LMDB 1.7.3 wheel can fail on import
on Python 3.14.

## From Github Source

This approach is useful for obtain nightly builds by installing directly
from the source repository:

```bash
$ pip install git+https://www.github.com/NVIDIA/nvalchemi-toolkit.git
```

## Installation via `uv`

Use `uv pip install` for a released package or `uv sync` in a source checkout.

<details>
    <summary><b>Stable</b>, without cloning</summary>

Create a virtual environment to install a released version from PyPI.

```bash
$ uv venv

# CUDA 12.6
$ uv pip install --torch-backend cu126 'nvalchemi-toolkit[cu12]'

# CUDA 13.0
$ uv pip install --torch-backend cu130 'nvalchemi-toolkit[cu13]'
```

For MACE and cuEquivariance support, select the matching variant:

```bash
# CUDA 13 MACE stack
$ uv pip install --torch-backend cu130 'nvalchemi-toolkit[cu13,mace]'

# CUDA 12 MACE stack
$ uv pip install --torch-backend cu126 'nvalchemi-toolkit[cu12,mace]'
```

UMA uses standalone CUDA variants to stay in its own environment:

```bash
# CUDA 12 UMA stack
$ uv pip install --torch-backend cu126 'nvalchemi-toolkit[uma-cu12]'

# CUDA 13 UMA stack
$ uv pip install --torch-backend cu130 'nvalchemi-toolkit[uma-cu13]'
```

```{tip}
`--torch-backend` tells `uv pip` which PyTorch index to use for packages such
as Torch and TorchVision. `cu126` selects CUDA 12.6 and `cu130` selects CUDA
13.0. The Toolkit extra selects the corresponding Toolkit dependencies.
[PyTorch backend selection in uv](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection).
```

When you configure additional indexes, `uv` uses the first index that lists
each package by default. If you need to compare versions across indexes, for
example when the first index lists a dependency but has no compatible build,
`--index-strategy unsafe-best-match` lets `uv` consider candidates from all
configured indexes. A same-named package from another index can then win.
This weakens protection against dependency confusion. Keep the default unless
you need that behavior and trust every configured index.
[Index strategies in uv](https://docs.astral.sh/uv/concepts/indexes/#searching-across-multiple-indexes).

</details>

<details>
    <summary><b>Nightly</b>, with cloning</summary>

This method is recommended for local development and testing.

```bash
$ git clone git@github.com:NVIDIA/nvalchemi-toolkit.git
$ cd nvalchemi-toolkit
$ uv sync --extra cu13
```

`uv sync` creates or updates the repository `.venv`, installs the local
`nvalchemi-toolkit` package in editable mode, installs the default dependency
groups, and uses `uv.lock` for reproducible versions. The checkout already
defines its package indexes and resolver strategy in `pyproject.toml`.
Select exactly one CUDA extra when syncing.

```bash
# Default development stack: CUDA 13
$ uv sync --extra cu13

# CUDA 12 stack for systems that have not moved to CUDA 13 yet
$ uv sync --extra cu12

# MACE support follows the same split
$ uv sync --extra cu13 --extra mace
$ uv sync --extra cu12 --extra mace

# UMA uses a separate environment because it conflicts with MACE and build
$ UV_PROJECT_ENVIRONMENT=.venv-uma-cu12 \
    uv sync --extra uma-cu12 --no-group build
$ UV_PROJECT_ENVIRONMENT=.venv-uma-cu13 \
    uv sync --extra uma-cu13 --no-group build
```

`UV_PROJECT_ENVIRONMENT` gives UMA its own virtual environment.
`--no-group build` skips the default build dependencies, which require a newer
`setuptools` release than FairChem allows.

The CUDA extras are intentionally mutually exclusive. Do not use
`uv sync --all-extras`, because it requests mutually exclusive CUDA, MACE, and
UMA variants in one environment.

Use the same CUDA extra when running commands through `uv run`. By default,
`uv run` checks and syncs the project environment before executing the command;
bare `uv run ...` does not remember that the environment was previously synced
with `cu12`.

```bash
# Default CUDA 13 stack
$ uv run --extra cu13 pytest test/

# CUDA 12 stack
$ uv run --extra cu12 pytest test/

# CUDA 12 stack with MACE support
$ uv run --extra cu12 --extra mace pytest test/
```

The Makefile threads the selected extra through both `uv sync` and `uv run`:

```bash
# Default CUDA 13 stack
$ make test

# CUDA 12 stack
$ make test CUDA_EXTRA=cu12

# CUDA 12 stack with MACE support
$ make test CUDA_EXTRA=cu12 OPTIONAL_EXTRAS=mace
```

After a known-good sync, `uv run --no-sync ...` can run without modifying the
environment, but it also skips uv's normal environment check.

The repository includes the `docs` dependency group by default. Use `--dry-run`
to preview changes and `--locked` to require the existing lockfile.

```bash
# Verify the environment would sync without changing it
$ uv sync --extra cu13 --dry-run

# Fail if uv.lock would need to change
$ uv sync --extra cu13 --locked
```

</details>

<details>
    <summary><b>Nightly</b>, without cloning</summary>

```{warning}
Installing nightly versions without cloning the codebase is not recommended
for production settings!
```

```bash
$ uv venv
$ uv pip install \
    --torch-backend cu130 \
    'nvalchemi-toolkit[cu13] @ git+https://www.github.com/NVIDIA/nvalchemi-toolkit.git'
```

</details>

<details>
    <summary>As a package dependency</summary>

To add `nvalchemi` as a dependency to your project via `uv`:

```bash
# add the last stable version
$ uv add nvalchemi
# nightly version; best practice is to pin to a version release
$ uv add "nvalchemi @ git+https://www.github.com/NVIDIA/nvalchemi-toolkit.git"
```

</details>

## Installation with Conda & Mamba

The installation procedure should be similar to other environment management tools
when using either `conda` or `mamba` managers; assuming installation from a fresh
environment:

```bash
# create a new environment named nvalchemi if needed
mamba create -n nvalchemi python=3.12 pip
mamba activate nvalchemi
```

With the environment active, run the {ref}`CUDA pip commands <cuda-wheels-with-pip>`
for your CUDA version.

## Next Steps

You should now have a local installation of `nvalchemi` ready for whatever
your use case might be! To verify, you can always run:

```bash
$ python -c "import nvalchemi; print(nvalchemi.__version__)"
```

If that doesn't resolve, make sure you've activated your virtual environment. Once
you've verified your installation, you can:

1. **Explore examples & benchmarks**: Check the `examples/` directory for tutorials
2. **Read Documentation**: Browse the user and API documentation to determine how to
integrate ALCHEMI Toolkit into your application.
