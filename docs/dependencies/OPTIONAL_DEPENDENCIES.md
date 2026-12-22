# Optional Dependencies Guide

Choose a frozen Python profile and provision any external runtime the selected
backend requires. The [setup guide](../SETUP.md) owns interpreter and platform
constraints. [Framework availability](../execution/FRAMEWORK_AVAILABILITY.md)
describes runtime checks and model admission.

## Quick Reference

| Framework | Status | Purpose | Install Command | Pipeline Step |
|-----------|--------|---------|-----------------|---|
| PyMDP | Core | POMDP agent simulation (pymdp 1.0.0; discrete categorical models) | `uv sync` | 12 (Execute) |
| JAX + Flax | Core | JAX neural networks; discrete factorized and continuous LGSSM programs | `uv sync` | 12 (Execute) |
| NumPyro | Core | Probabilistic programming; discrete and continuous LGSSM | `uv sync` | 12 (Execute) |
| DisCoPy | Core | Category theory / string diagrams (discrete categorical models) | `uv sync` | 12 (Execute) |
| Stan | Optional | cmdstanpy driver for HMM (discrete) and LGSSM (continuous) programs | `uv sync --extra stan` + local CmdStan | 12 (Execute) |
| RxInfer.jl | Optional (Julia) | Julia probabilistic inference (discrete + continuous LGSSM) | `julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using Pkg; Pkg.instantiate()'` | 12 (Execute) |
| ActiveInference.jl | Optional (Julia) | Julia Active Inference (discrete categorical models) | `julia --startup-file=no --project=src/gnn/execute/activeinference_jl -e 'using Pkg; Pkg.instantiate()'` | 12 (Execute) |
| PyTorch | Optional | Categorical tensor simulation and continuous LGSSM | `uv sync --frozen --extra torch` | 12 (Execute) |
| Lean | Optional | GNN document verification through the [FEP_Formal bridge](../other/fep_lean/README.md) | Provision the intended FEP_Formal checkout | 12 (Execute) |
| bnlearn | Optional | Finite-model Bayesian filtering and synthetic parameter-learning demonstrations | `uv sync --frozen --extra bnlearn` | 12 (Execute) |
| Plotly | Core | Interactive visualizations | `uv sync` | 8-9 (Visualization) |
| GraphViz | Optional | Advanced graph layouts | `brew install graphviz` / `apt-get install graphviz` | 8-9 (Visualization) |

Core packages come from `[project.dependencies]`. The lock also resolves
optional groups such as `torch` and `bnlearn`, which are installed when selected.
Julia backends require Julia and their respective project environments.
[Package metadata](../../pyproject.toml) · [Lockfile](../../uv.lock)

---

## Detailed Framework Information

### PyMDP - Core Simulation Framework

**Status**: Installed by the core `uv sync` environment.

**What it does**: Enables execution of rendered Python code for POMDP simulations using the PyMDP library

**Used in**: Step 12 (Execute) - Simulation execution

**Installation**:

```bash
# Via UV core dependency sync
uv sync

# Or individual package
uv pip install inferactively-pymdp
```

**Error if missing**:

```
ERROR:gnn.execute.pymdp.executor:PyMDP import failed: No module named 'pymdp.agent'
```

**Impact on pipeline**:

- ✅ Pipeline continues successfully
- ✅ DisCoPy and ActiveInference.jl still work
- ⚠️ PyMDP simulations are skipped
- Result: Python core backends (JAX, NumPyro, DisCoPy) still run; only the PyMDP backend is skipped

**When to install**:

- You need PyMDP-based POMDP simulations
- You're testing all supported frameworks
- You want comprehensive framework coverage

**When you don't need it**:

- You only need Julia (ActiveInference.jl, RxInfer) simulations
- You only need Python-based simulations (JAX, DisCoPy)
- You want a minimal installation

### Flax - Core JAX Dependency

**Status**: Installed by the core `uv sync` environment.

**What it does**: Enables execution of JAX-based neural network code for Active Inference models

**Used in**: Step 12 (Execute) - JAX simulation execution

**Installation**:

```bash
# Via UV core dependency sync
uv sync

# Or individual package
uv pip install flax
```

**Error if missing**:

```
ModuleNotFoundError: No module named 'flax'
```

**Impact on pipeline**:

- ✅ Pipeline continues successfully
- ✅ JAX rendering still works (code generation succeeds)
- ⚠️ JAX simulations fail to execute
- Result: other core backends (PyMDP, NumPyro, DisCoPy) still run; only the JAX backend is skipped

**When to install**:

- You need JAX neural network simulations
- You're using JAX-based Active Inference implementations
- You want to execute JAX-rendered code

**When you don't need it**:

- You don't use JAX for simulations
- You prefer Julia or Python alternatives
- You want a lighter installation

### RxInfer.jl - Optional Julia Framework

**Status**: ❌ Requires Julia; RxInfer is pinned by a committed Julia environment (not installed by default)

**What it does**: Enables execution of Julia code for probabilistic inference simulations using RxInfer via a genuine `@model` + `infer()` variational message-passing pipeline.

**Used in**: Step 12 (Execute) - RxInfer execution

**Installation**: RxInfer 6.1.0 and all Julia dependencies are pinned by the
committed environment under `src/gnn/execute/rxinfer/` (`Project.toml` +
`Manifest.toml`). Install by activating + instantiating that environment — there
is no runtime `Pkg.add`:

```bash
julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using Pkg; Pkg.instantiate()'
```

The runner invokes `julia --startup-file=no --project=src/gnn/execute/rxinfer <script>`.

**Prerequisites**: Julia must be installed (`julia --version`)

**Error if missing**:

```
ERROR: LoadError: ArgumentError: Package RxInfer not found in current path.
Run `julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using Pkg; Pkg.instantiate()'` to instantiate the committed RxInfer environment.
```

**Impact on pipeline**:

- ✅ Pipeline continues successfully
- ✅ RxInfer code rendering still works
- ⚠️ RxInfer simulations fail to execute
- Result: Python core backends run; Julia backends (RxInfer.jl, ActiveInference.jl) are skipped without Julia

**When to install**:

- You need Julia-based probabilistic inference
- You're testing RxInfer simulations
- You work primarily with Julia

**When you don't need it**:

- You don't use Julia
- You prefer Python frameworks (PyMDP, JAX)
- You want quick prototyping without Julia overhead

---

## Visualization Dependencies

### Plotly - Core Interactive Visualization Dependency

**Status**: Installed by the core `uv sync` environment.

**What it does**: Enables interactive 3D visualizations and web-based charts

**Used in**: Step 9 (Advanced Visualization) - Advanced visualization features

**Installation**:

```bash
# Via UV core dependency sync
uv sync

# Or individual package
uv pip install plotly
```

**Impact on pipeline**:

- ✅ Static visualizations still work (matplotlib-based)
- ⚠️ Interactive visualizations are skipped
- Result: Basic visualization features work, advanced features disabled

**When to install**:

- You need interactive 3D plots
- You want web-based visualization dashboards
- You're sharing visualizations as HTML files

### GraphViz - Optional Graph Layout Engine

**Status**: ❌ Not installed by default (OPTIONAL)

**What it does**: Provides advanced graph layout algorithms for network visualizations

**Used in**: Step 8-9 (Visualization) - Graph layout optimization

**Installation**:

**macOS**:

```bash
brew install graphviz
```

**Linux (Ubuntu/Debian)**:

```bash
apt-get install graphviz
```

**Windows**:
Download from: <https://graphviz.org/download/>

**Impact on pipeline**:

- ✅ Basic visualizations work (using networkx layouts)
- ⚠️ Advanced graph layouts fall back to simpler algorithms
- Result: Visualizations still generated, possibly less optimal

**When to install**:

- You need Graphviz-specific layout algorithms
- Your graphs have complex structures
- You want publication-quality layouts

---

## Installation Strategies

### Strategy 1: Minimal Installation (Fastest)

Install the runtime dependencies for a core-only checkout.

```bash
uv sync --frozen --no-dev --python 3.14
```

This profile includes PyMDP, JAX with Flax, NumPyro, and DisCoPy. Consult each
backend's admission guide to select a compatible model and execution path.

### Strategy 2: Standard Installation (Balanced)

Use the default development group for the repository's tests and tools. Add
the extras your work needs in the same sync command. This example selects both
the PyTorch and bnlearn runtime extras.

```bash
uv sync --frozen --python 3.14 --extra torch --extra bnlearn
```

Keep every needed extra in later sync commands so uv retains the requested
environment across updates.

### Strategy 3: Complete Installation (All Features)

Use the supported Python 3.12 profile to install all declared Python extras.

```bash
uv sync --frozen --all-extras --python 3.12
```

The `bnlearn` and `all` extras also install PyGAM through LiNGAM. GNN itself
does not call PyGAM. PyGAM 0.8.0 and 0.9.1, which the lock selects, import but
fail when they fit a model with the locked NumPy and SciPy. PyGAM 0.12.0 fixes
the fit but declares SciPy below 1.17, while the locked ngc-learn needs at
least 1.18.1, so no single `all` resolution satisfies both. To fit a PyGAM
model in this environment, override that one SciPy limit after the sync:

```bash
echo 'scipy>=1.18.1' > /tmp/pygam-overrides.txt
UV_OVERRIDE=/tmp/pygam-overrides.txt uv pip install 'pygam==0.12.0'
```

This pair passed a fit check on Python 3.12 and 3.14 with NumPy 2.5.5 and
SciPy 1.18.1. `uv pip check` then reports the SciPy limit as unmet, and a later
`uv sync` restores the locked PyGAM.
[Fit check](../development/installed_platform_acceptance.md#check-the-installed-dependency-graph-and-storage)
· [Tracking issue](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/issues/486)

Provision the external tools required for the selected path, such as Julia and
its pinned project, CmdStan, Graphviz, or the FEP_Formal Lean workspace. Then
check the prepared environment with `uv run --frozen --no-sync gnn health`.
[Setup guide](../SETUP.md) · [Framework availability](../execution/FRAMEWORK_AVAILABILITY.md)

---

## Checking What's Installed

### Check installed packages

```bash
# List installed Python packages
uv pip list | grep -E "pymdp|flax|plotly"

# Check for system dependencies
which julia  # Julia installed?
which dot    # GraphViz installed?
```

### Check Framework Availability at Runtime

```bash
# Run the setup step with verbose mode
uv run python src/gnn/1_setup.py --verbose

# Or check within Python
uv run python -c "
try:
    import pymdp
    print('PyMDP: Available')
except:
    print('PyMDP: Not installed')
    
try:
    import flax
    print('Flax: Available')
except:
    print('Flax: Not installed')
"
```

### Check MCP Tool Registration

```bash
# See which modules successfully loaded
uv run python src/gnn/21_mcp.py --verbose

# Grep output for successfully loaded modules
grep -i "successfully loaded" output/21_mcp_output/*.log
```

---

## Troubleshooting

### Issue: "PyMDP not available" warning during execution

**Cause**: PyMDP not installed

**Solutions**:

1. Install PyMDP through the core environment: `uv sync`
2. Or use other frameworks: Execution continues with available frameworks
3. Check installation: `uv run python -c "import pymdp; print(pymdp.__version__)"`

### Issue: JAX simulations fail but rendering works

**Cause**: Flax not installed (JAX is installed but Flax is missing)

**Solutions**:

1. Install Flax through the core environment: `uv sync`
2. Or skip JAX simulations in Step 12 settings
3. Check installation: `uv run python -c "import flax; print(flax.__version__)"`

### Issue: RxInfer simulations skipped

**Cause**: RxInfer.jl environment not instantiated / Julia not found

**Solutions**:

1. Instantiate the committed RxInfer env: `julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using Pkg; Pkg.instantiate()'` (no runtime `Pkg.add`)
2. Verify Julia: `julia --version`
3. Check installation: `julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using RxInfer'`

### Issue: Advanced visualizations not generating

**Cause**: GraphViz or Plotly not installed

**Solutions**:

1. Install GraphViz (system): See installation steps above
2. Install Plotly through the core environment: `uv sync`
3. Run Step 9 with verbose: `uv run python src/gnn/9_advanced_viz.py --verbose`

---

## Recommendations by Use Case

- For a first model or deployment, select the runtime-only profile and add
  the prerequisites of the target backend. [Deployment guide](../deployment/README.md)
- For contribution and CI, select the repository profile for the relevant gate.
  [Gate and CI run guide](../RUN_GUIDE.md)
- For research and publication, record the interpreter, selected extras,
  native runtime identities, and model-specific acceptance. [Release procedure](../releases/README.md)

---

## FAQ

**Q: Do I need to install all optional dependencies?**  
A: Install the dependencies required by the selected model and backend. The
renderer and executor each report their own admission and runtime outcomes.

**Q: Will the pipeline fail if I don't install optional dependencies?**  
A: Optional backend availability affects the reported outcome and can fail an
explicit request. See the Step 12 outcome rules below.

**Q: How many frameworks do I need for success?**  
A: The Step 12 outcome contract classifies each run: any failed script marks the
run `failed`; skipped optional frameworks yield `success_with_skips`; all
executed scripts succeeding yields `success`. Explicit (non-preset) framework
requests are strict — a failed or skipped requested framework fails the run.
See `src/gnn/execute/processor/summary.py::_classify_execute_outcome`.

**Q: Can I install dependencies later?**  
A: Yes. The pipeline detects available frameworks at execution time. Install a new framework and re-run Step 12.

**Q: What's the best framework to start with?**  
A: PyMDP, JAX, NumPyro, and DisCoPy are installed with the core `uv sync` — start with those. Add the Julia frameworks (RxInfer.jl, ActiveInference.jl) if you have Julia installed.

---

## Performance Impact

Measure installation size and timing in the intended platform and profile.
For runtime comparisons, record the backend, admitted model, and observed run
outputs. [Performance guide](../performance/README.md)

---

## Contributing

If you encounter issues with optional dependencies:

1. Check the supported interpreter, selected extras, and required native runtimes.
2. Reproduce in a fresh environment using the matching frozen profile.
3. Report the Python version, operating system, sync command, and readiness or execution diagnostics.
   [Troubleshooting guide](../troubleshooting/README.md)
