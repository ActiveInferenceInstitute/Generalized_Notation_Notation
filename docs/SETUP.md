# GNN Project Setup Guide

For a first model, install the released wheel in an empty directory. Use a checkout
and the committed lock for development or native backend qualification. The
supported package manager is `uv`. Required and optional dependencies, interpreter
markers and platform constraints are declared in `pyproject.toml` and `uv.lock`.

## Start with the released wheel

Run these commands in an empty directory with `uv`, `curl` and `sha256sum`
available. Download the wheel for the [v6.0.0 release](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v6.0.0)
from its immutable bundle and verify its SHA-256 before installing:

```bash
wheel=generalized_notation_notation-6.0.0-py3-none-any.whl
bundle=https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e9fc507386259a6d04f45ae0e1e5991d0b0cec28
curl --fail --location --output "$wheel" "$bundle/$wheel"
printf '%s  %s\n' 54dd67a4fe648f6d706c8e269aba1119e096eee34c0740c00c3d81eab87e31c8 "$wheel" \
  | sha256sum --check
```

After the hash check passes, install and exercise a packaged template:

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python "$wheel"
.venv/bin/python -c 'from importlib.metadata import version; print(version("generalized-notation-notation"))'
.venv/bin/gnn templates list
.venv/bin/gnn pull pomdp-gridworld-3x3 --output-dir models
.venv/bin/gnn validate models/pomdp_gridworld_3x3.md --strict
.venv/bin/gnn extract models/pomdp_gridworld_3x3.md --strict --json
```

The metadata command prints `6.0.0`. `.venv/bin/gnn --version` reads the
same package metadata. See the
[interoperability guide](development/interop.md#importer-conformance) for
checking a consumer's own pin and specifications.

## Checkout fast path

Run the following commands from the repository root after cloning it as
described under [Installation](#installation).

```bash
UV_PYTHON=3.14 uv sync --frozen --extra dev
uv run --frozen --no-sync gnn health
```

`health` returns 2 for degraded readiness, including unprovisioned optional
tools. Inspect its diagnoses; generator imports do not certify native execution.

Then validate a model or run a focused pipeline path:

```bash
uv run --frozen --no-sync gnn validate input/gnn_files/discrete/two_state_bistable.md
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/basics \
  --output-dir /tmp/gnn-setup-example \
  --only-steps "3,5" \
  --verbose
```

The pipeline returns 2 for completed work with warnings and 1 for failure.
Inspect the summary and step outcomes rather than discarding a nonzero status.

The checked-in `input/config.yaml` is loaded automatically by `src/gnn/main.py`; see the
[configuration guide](configuration/README.md) for its supported sections.

## Running the pipeline

Run the full pipeline, a step selection, or one step directly. Every form writes
under `--target-dir`; use an explicit output directory for diagnostics.

```bash
# Full pipeline.
uv run python src/gnn/main.py --target-dir input/gnn_files --verbose

# Parsing, rendering and execution only.
uv run python src/gnn/main.py --only-steps "3,11,12" --verbose

# A single step module.
uv run python src/gnn/3_gnn.py --target-dir input/gnn_files --verbose
```

## Requirements

- Python `>=3.12,<3.15` is the declared package range; use Python 3.14 for the
  default profile. See the current
  [CI workflow](../.github/workflows/ci.yml) for tested interpreter splits;
  a compatible dependency install does not establish every native backend's
  readiness on that interpreter or OS.
- `uv >=0.13.6,<0.14` is the declared tool range. CI pins 0.13.6. See the
  [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).
- Installed-wheel acceptance covers declared Linux, macOS and Windows lanes; see
  the [platform guide](development/installed_platform_acceptance.md) for exact
  interpreter/OS scope. Optional Julia, GUI, audio and Graphviz paths need their
  own provisioning and acceptance.
- Allow space for the interpreter, locked dependencies, caches and generated
  artifacts. Optional backends and manuscript rendering add substantial storage.

Optional system tools:

- Julia for RxInfer.jl and ActiveInference.jl.
- Graphviz for graph layouts that invoke the Graphviz executable.
- A local Ollama installation for the default Step 13 local-LLM path.

## Installation

### 1. Clone and enter the repository

```bash
git clone https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git
cd Generalized_Notation_Notation
```

For a versioned install of the published release, check out its tag:

```bash
git checkout v2026.12.16
```

That tag locks RxInfer **6.1.0**. To use the RxInfer **6.4.0** instructions
below, use a checkout that contains the 6.4.0 lock instead, and follow the
setup guide from that checkout.

### 2. Install the project environment

```bash
# Runtime only.
uv sync --frozen --no-dev --python 3.14

# Runtime and the default development, test, lint, and documentation group.
uv sync --frozen --python 3.14

# Every declared optional group, using the Python 3.12 profile.
uv sync --frozen --all-extras --python 3.12
```

A plain `uv sync` includes:

- Language and data support: Pydantic, JSON Schema, Rich, Packaging, msgpack,
  defusedxml and Pygments.
- Scientific stack: NumPy, Matplotlib, Pillow, NetworkX, PyYAML, psutil, httpx
  and aiohttp.
- Active Inference: `inferactively-pymdp` (the JAX-first rewrite), Equinox and
  multimethod.
- Step 12 Python backends: `jax[cpu]`, `jaxlib`, Flax, Optax, NumPyro and
  DisCoPy.
- LLM (Step 13+): `openai`, the `ollama` client and `python-dotenv` are core
  dependencies, so no extra is required for the local or cloud LLM path.
- Development tooling from the default PEP 735 `dev` group: pytest, Ruff, mypy,
  documentation and profiling tools. Use `--no-dev` for runtime only; the
  separate `--extra dev` adds CmdStanPy.

The GUI and all-extras profiles declare Gradio 6.32.0 or newer and resolve
with the Pillow 13 minimum using the ordinary resolver. Use the frozen
commands above for lock-based reproduction and see the
[runtime profiles](../README.md#runtime-defaults-and-required-profiles)
for the native GUI and image checks.

Do not create a second `src/.venv`; the project environment belongs at the repository
root and is managed by `uv`.

### 3. Run the setup step when needed

Step 1 wraps environment checks and optional-group installation:

```bash
uv run python src/gnn/1_setup.py --dev --verbose
uv run python src/gnn/1_setup.py --install-all-extras
uv run python src/gnn/1_setup.py \
  --install-optional \
  --optional-groups "audio,gui,graphs"
```

To recreate the UV environment through the supported flag:

```bash
uv run python src/gnn/1_setup.py --recreate-uv-env --dev
```

The main pipeline also accepts `--recreate-uv-env`.

## Verification

After installation, check the core Python, Active Inference and visualization
imports in the project environment:

```bash
uv run python -c "from pymdp.agent import Agent; print('PyMDP OK')"
uv run python -c "import jax.numpy as jnp; print('JAX OK')"
uv run python -c "import plotly.express as px; print('Plotly OK')"
```

A passing import proves the packages resolve. It does not prove native backend
execution; use `gnn health`, the execution summary and the
[platform guide](development/installed_platform_acceptance.md) for readiness.

## Dependency groups

The declared groups are visible in `pyproject.toml`:

| Group | Intended surface |
|---|---|
| `dev` | CmdStanPy extra. The separate default `dev` dependency group supplies test, lint, typing, and docs tools. |
| `api` | Starlette, FastAPI and Uvicorn |
| `audio` | Librosa, SoundFile, and Pedalboard |
| `gui` | Gradio, Watchdog and WebSockets. Use Python 3.12 for interactive callbacks. |
| `graphs` | Python Graphviz bindings |
| `ml-ai` | SciPy, scikit-learn, and Transformers |
| `research` | Jupyter, SymPy, Numba, Cython, Setuptools, Bleach and research utilities |
| `scaling` | Dask, Distributed, and Ray |
| `stan` | cmdstanpy driver for rendered Stan programs (needs a local CmdStan toolchain) |
| `torch` | PyTorch backend |
| `torchlens` | PyTorch plus TorchLens for opt-in op-level capture (`GNN_TORCHLENS_CAPTURE=1`) |
| `bnlearn` | bnlearn runtime for rendered `.py`/`.R` Bayesian network programs |
| `cpomdp` | Experimental continuous POMDP backend (`cpomdp`, exact pin) |
| `thrml` | Experimental categorical sampling backend (`thrml`, exact pin) |
| `ngclearn` | Experimental neural simulation (`ngclearn`, `ngcsimlib`) |
| `lsp` | `pygls` and `lsprotocol` for the language server |
| `geo-infer` | H3 geospatial indexing used by GEO_INFER integration surfaces |
| `all` | The optional groups above combined as a manually maintained extra |

Install a group directly with `uv sync --frozen --extra GROUP`; use `--all-extras` for all
optional groups. The per-group subsections below give each group's packages and
intended surface; the installer command above covers every one of them.

### `dev`: Development profile

- **Packages**: the default PEP 735 `dev` dependency group supplies pytest,
  pytest-cov, pytest-xdist, Ruff, mypy, Bandit, Sphinx, JupyterLab and profiling
  tools. Ruff supplies the formatter, import and lint roles; Black, isort,
  Flake8 and Pylint are not separate declared tooling dependencies. The separate
  `dev` extra is `cmdstanpy>=1.2`, mirroring the `stan` driver extra.
- **Use case**: development, testing, linting, typing and documentation builds.
- **Installation**: `uv sync` includes the default tooling group;
  `uv sync --extra dev` also includes CmdStanPy. Use `uv sync --no-dev` for
  runtime dependencies without the default development group.

### `api`: REST API server

- **Packages**: `starlette>=1.0.1`, `fastapi>=0.100.0`, `uvicorn[standard]>=0.23.0`.
- **Use case**: running the GNN REST API server (`src/gnn/api/`).

### `ml-ai`: Machine learning

- **Packages**: `transformers>=5.10.0`, `scipy>=1.17.1`, `scikit-learn>=1.0.0`.
- **Use case**: deep learning and scientific computing beyond the core Step 12
  backends. PyTorch ships in its own `torch` group, not here.

### `audio`: Audio processing and sonification

- **Packages**: `librosa>=0.10.0`, `soundfile>=0.12.0`, `pedalboard>=0.7.0`.
- **Use case**: audio analysis and sonification of model dynamics (Step 15).

### `gui`: Interactive GUI

- **Packages**: `watchdog>=4.0`, `websockets>=16.0`, `gradio>=6.32.0`.
- **Use case**: GUI interfaces for model construction (Step 22).
- **Installation**: `uv sync --frozen --extra gui --python 3.12` uses the
  committed lock. Ordinary `pip install '.[gui]'` resolves Gradio 6.32.0 or
  newer with Pillow 13 or newer. See the
  [runtime profiles](../README.md#runtime-defaults-and-required-profiles).

### `graphs`: Graphviz bindings

- **Packages**: `graphviz>=0.20.0`.
- **Use case**: system Graphviz graph layouts (Steps 8-9).

### `research`: Research and notebooks

- **Packages**: `setuptools>=83.0.0`, `bleach>=6.4.0`, `jupyterlab>=4.6.4`,
  `jupyter-server>=2.20.0`, `sympy>=1.12.0`, `numba>=0.57.0`, `cython>=3.0.0`.
- **Use case**: notebook-based research workflows for non-developer users. The
  Jupyter entries intentionally duplicate `dev` group entries: this group targets
  end users who do not install the development group.

### `scaling`: Distributed execution

- **Packages**: `dask>=2023.0.0`, `distributed>=2023.0.0`, `ray>=2.0.0`.
- **Use case**: distributed execution of parameter sweeps
  (`execute/distributed.py`).

### `stan`: Stan backend executor

- **Packages**: `cmdstanpy>=1.2`.
- **Use case**: Step 12 execution of the Stan programs rendered by Step 11 (HMM
  forward-algorithm models and continuous linear-Gaussian models).
- **Toolchain**: install CmdStan once after the extra:
  `uv run python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"` (needs a
  C++ compiler and `make`). Without a toolchain Step 12 reports Stan scripts as
  `skipped`, never as failed.

### `torch`: PyTorch backend

- **Packages**: `torch>=2.13.0`. That floor resolves GHSA-rrmf-rvhw-rf47, the
  advisory that previously kept torch out of the default lock.
- **Use case**: Step 11 rendering and Step 12 execution of the PyTorch backend
  (discrete tensor POMDPs and native continuous linear-Gaussian models).
  Rendering is codegen-only and Step 12 skips the backend gracefully when the
  package is absent.

### `torchlens`: TorchLens capture for the PyTorch backend

- **Packages**: `torch>=2.13.0` and `torchlens>=3.0.2,<4`.
- **Use case**: opt-in op-level capture in the supervised Step 12 PyTorch child
  when `GNN_TORCHLENS_CAPTURE=1`; the pipeline parent never imports it.

### `bnlearn`: Bayesian networks

- **Packages**: `bnlearn>=0.14.0` plus its resolved dependencies (`pgmpy`
  arrives transitively with its own floors).
- **Use case**: native Bayesian-network programs generated by the bnlearn
  backend. Rendered `.R` programs need Rscript and R's bnlearn package; rendered
  `.py` programs need the Python extra.

### `cpomdp`: Experimental continuous POMDP

- **Packages**: `cpomdp==0.5.1`.
- **Use case**: experimental continuous-POMDP backend; install the extra and
  then select the model's backend explicitly. Installing the extra is separate
  from qualifying a particular continuous model.

### `thrml`: Experimental categorical sampling

- **Packages**: `thrml==0.1.4`.
- **Use case**: experimental CPU/JAX Gibbs sampling backend; no hardware
  execution claim. Select it explicitly per model.

### `ngclearn`: Experimental neural simulation

- **Packages**: `ngclearn>=3.2.2`, `ngcsimlib>=3.1.1` (Python >=3.12, the
  package floor).
- **Use case**: continuous linear-Gaussian LGSSM render and Step 12 execution
  via `src/gnn/execute/ngclearn/`. ngc-learn has a continuous-only contract; as
  a non-default extra its absence is reported by the shared availability probe.

### `lsp`: Language server

- **Packages**: `pygls>=1.3.1`, `lsprotocol>=2023.0.0`.
- **Use case**: the [GNN language server](../src/gnn/lsp/README.md).

### `geo-infer`: Geospatial indexing

- **Packages**: `h3>=4.5.0,<5` in the declared 4.x range.
- **Use case**: H3 geospatial indexing used by GEO_INFER integration surfaces.

### `all`: Everything

- **Packages**: the union of every group above, with `cpomdp==0.5.1` and
  `thrml==0.1.4` at their exact pins.
- **Maintenance**: this list duplicates packages from the named groups by hand;
  when a package is added to a named group, add it here too.

> **Core vs optional**: `inferactively-pymdp`, `jax[cpu]`, `jaxlib`, `flax`,
> `optax`, `numpyro`, and `discopy` are **core** dependencies installed by a
> plain `uv sync` — no extra is required for the Step 12 Python backends.
> Julia backends (RxInfer.jl, ActiveInference.jl) additionally require a local
> Julia installation and separate committed environments. See
> [Julia targets](#julia-targets) for the exact RxInfer runtime and setup commands.
> `activeinference_jl/Project.toml` pins `Distributions < 0.25.126` because
> DistributionsAD 0.6.58 does not precompile against newer releases.

### Exact pins and resolved versions

Versions are pinned in `uv.lock`; `pyproject.toml` declares the floor
constraints. Notable floors:

- Python `>=3.12,<3.15`.
- `inferactively-pymdp>=1.0.5` on every supported Python (the JAX-first
  rewrite; 1.0.5 lifts the `jax<0.11.1` cap that split 1.0.4/1.0.3 by
  interpreter).
- `jax[cpu]>=0.7.0,<0.13`, `jaxlib>=0.7.0,<0.13`, `flax>=0.12.9`,
  `optax>=0.1.0`, `numpyro>=0.22` (0.22 carries the jax 0.11 compatibility
  fix), `discopy>=1.1.0`.
- `pillow>=13.0.0` and `aiohttp>=3.14.4` carry the current image-decoder and
  HTTP advisories' fixes.
- `numpy>=2.0`, `matplotlib>=3.9.0`, `networkx>=3.6.1`, `pyyaml>=6.0`.

Run `uv lock --check` and `uv sync --frozen` for the authoritative resolved
set. See `[project.optional-dependencies]` in `pyproject.toml` for the complete
optional-extra registry.

## Framework Selection Strategies

Use the `--frameworks` option on Step 11 and Step 12 to select `all`, `lite`, or a
comma-separated list. The same selection is available through `src/gnn/main.py`.

## Framework boundaries

The [renderer registry](../src/gnn/render/framework_registry.py) owns generators
and model-kind support. The [direct executor specifications](../src/gnn/execute/executor_specs.py)
and [pipeline discovery](../src/gnn/execute/detection.py) own execution wiring and
presets. See [framework availability](execution/FRAMEWORK_AVAILABILITY.md) for
admission and readiness; registration alone does not certify native execution.

Stan needs the `stan` extra plus CmdStan. bnlearn needs its Python extra or
Rscript and R's bnlearn package for `.R` programs. Julia targets use their committed
project environments. Experimental cpomdp and THRML require explicit selection;
ngc-learn has a continuous-only contract. Other composition and model-kind
restrictions remain adapter-specific. Missing runtimes retain skipped/unavailable
outcomes, and unsupported renders are never executed for that model.

### Python targets

The normal sync installs the core Python targets:

```bash
uv run python -c "import jax, numpyro, discopy; print('JAX, NumPyro, and DisCoPy OK')"
uv run python -c "from pymdp import Agent; print('PyMDP OK')"
```

For PyTorch or bnlearn, install their declared extra and consult
`src/gnn/render/framework_registry.py` for model-kind admission and readiness.
They are optional dependencies; a rendered script is not evidence of native
execution or a successful current run.

### Julia targets

These commands are for checkouts with the [RxInfer 6.4.0 lock](../src/gnn/execute/rxinfer/Manifest.toml),
which also pins GraphPPL **5** and ReactiveMP **7.2**. For `v2026.12.16`,
use the setup instructions at that tag with its **6.1.0** lock.

Put Julia **1.13.5** on `PATH`. From the repository root, instantiate the
committed environment, then load all required modules to warm their caches
before the pipeline's 30-second RxInfer readiness check:

```bash
julia --version
julia --startup-file=no --project=src/gnn/execute/rxinfer \
  -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=src/gnn/execute/rxinfer \
  -e 'using RxInfer, JSON, Distributions, StatsBase, GnnRxInferModels; @assert VERSION == v"1.13.5"; @assert pkgversion(RxInfer) == v"6.4.0"'
```

Julia 1.10 is the package compatibility floor, not the Julia version for
reproducing this lock and its native checks.

ActiveInference.jl uses its committed environment:

```bash
julia --startup-file=no --project=src/gnn/execute/activeinference_jl \
  -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=src/gnn/execute/activeinference_jl \
  -e 'using ActiveInference; println("ActiveInference.jl OK")'
```

Always pass the matching `--project` when checking or running generated Julia code.
Do not use a bare global `Pkg.add` command as the normal setup path.

## Common setup commands

```bash
# Check renderer and dependency status.
uv run gnn health
uv run gnn preflight

# Inspect all CLI surfaces.
uv run python src/gnn/main.py --help
uv run gnn --help

# Run tests.
uv run --extra dev python -m pytest tests/ -q \
  --ignore=tests/llm/test_llm_ollama.py \
  --ignore=tests/llm/test_llm_ollama_integration.py
```

For a focused diagnostic run, use `--verbose`, targeted step selection, and an
explicit output directory. Check the environment with `gnn health` or `gnn preflight`.

## Environment variables

Set provider and runtime variables in the shell or a local ignored `.env` file. Never
commit secrets.

- `OPENAI_API_KEY`: cloud LLM access.
- `OLLAMA_MODEL`, `OLLAMA_TEST_MODEL`: local model selection.
- `GNN_JAX_PLATFORM`: JAX device selection for PyMDP subprocesses.
- `GNN_SANDBOX`: Step 12 sandbox mode (`off`, `prefer`, or `require`).
- `GNN_ALLOW_UNSAFE_EXEC=1`: explicitly bypasses the Step 12 safety gate; use only
  for a deliberate, reviewed local test.

## Troubleshooting setup

- If `psutil` (or another core package) is missing, run the setup step:
  `uv run python src/gnn/1_setup.py --verbose`, or re-run `uv sync --frozen`.
- If pip reports an `externally-managed-environment` error, use the project
  environment instead of the system Python:
  `uv sync --frozen` then `uv run --frozen --no-sync python --version`.
- If imports fail after changing extras, run `uv sync --extra dev` again and inspect
  `uv run gnn health`.
- If PyMDP imports fail, remember the distribution is named `inferactively-pymdp`
  while its Python module is `pymdp`. Restore the frozen version split before
  diagnosing native dependencies:
  `uv sync --frozen` then
  `uv run --frozen --no-sync python -c "import pymdp; print(pymdp.__file__)"`.
- If JAX does not use a GPU, note that the frozen default is a CPU profile. GPU
  execution requires a separately selected and qualified JAX/CUDA profile,
  matching hardware and native drivers; a successful CPU installation does not
  establish GPU readiness. Keep such experiments separate from the frozen release
  environment.
- If Julia packages are not found, instantiate the matching committed environment
  with `--project` as shown above.
- If the type checker finds no models, pass a directory containing `.md` files via
  `--target-dir`; a single file path is not a directory discovery target.
- If a framework is unavailable, read the execution summary's skipped status before
  treating it as a pipeline failure.

## References

- [UV documentation](https://docs.astral.sh/uv/)
- [PyMDP repository](https://github.com/infer-actively/pymdp)
- [JAX documentation](https://jax.readthedocs.io/)
- [Architecture](../ARCHITECTURE.md) and [repository README](../README.md)
- [Dependency inventory](dependencies/OPTIONAL_DEPENDENCIES.md)
- [Troubleshooting](troubleshooting/README.md)

**Status**: maintained for Linux and macOS. The pipeline version is the one in
`pyproject.toml`; the command of record and the latest dated receipt live in the
[repository README](../README.md). Julia RxInfer execution uses the committed
[Julia environment](#julia-targets); local Ollama tests remain an explicit opt-in
surface.

## Related documentation

- [Configuration guide](configuration/README.md)
- [Quickstart](quickstart.md)
- [Framework availability](execution/FRAMEWORK_AVAILABILITY.md)
- [Troubleshooting](troubleshooting/README.md)
- [Dependency inventory](dependencies/OPTIONAL_DEPENDENCIES.md)
