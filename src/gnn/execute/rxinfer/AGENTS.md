# RxInfer.jl Execute Submodule - Agent Scaffolding

## Module Overview

**Purpose**: Execution of RxInfer.jl (Julia) probabilistic models generated from GNN specifications

**Parent Module**: Execute Module (Step 12: Simulation execution)

**Category**: Framework Execution / RxInfer.jl Simulation

---

## Maintain the installed native check

Edit the [course rule](../../../../docs/rxinfer/multiagent_trajectory_planning/HalfspaceNode.jl)
first and copy its exact bytes to [HalfspaceNode.jl](HalfspaceNode.jl).
The [source tests](../../../../tests/execute/test_julia_project_hygiene.py)
and [distribution checks](../../../../scripts/check_distribution_artifacts.py)
reject drift. Run [the installed procedure](README.md#verify-an-installed-wheel)
outside the checkout and record the actual Julia runtime and unchanged
project files. Keep the course independently runnable.

## Core Functionality

### Primary Responsibilities
1. Discover rendered RxInfer.jl scripts under `output/11_render_output/<model>/rxinfer/`
2. Run each script as a Julia subprocess under the committed project environment
3. Preserve canonical `simulation_results.json` artifacts for the Step 12 result
   extractor and Step 16 canonical analysis reader

### Key Capabilities
- Genuine ``@model`` + ``infer()`` variational message-passing inference execution
- **Offline batch inference (Bayesian smoothing)** — the pipeline runs ``infer()``
  on a pre-collected observation sequence, NOT online active inference. If
  ``infer()`` fails, the script crashes (no fallback).
- Reproducible Julia environment: `julia --startup-file=no --project=src/gnn/execute/rxinfer <script>`
  against the committed `Project.toml` + `Manifest.toml`; `setup_environment.jl`
  only runs `Pkg.instantiate()` (no runtime `Pkg.add`)
- Direct-file saved result helpers (`rxinfer_results.py`) for saved
  `free_energy`/`posteriors` payloads; canonical results use the analysis reader
- Cross-platform compatibility (Linux/macOS/Windows)

---

## API Reference

The runner names below are re-exported from `execute.rxinfer` (`__all__` in
`__init__.py`) and defined in `rxinfer_runner.py`. saved result helpers are
separate direct-module APIs and are not wired into the numbered pipeline.

### Public Functions

#### `is_julia_available(min_version: tuple = (1, 9, 0)) -> bool`
**Description**: Return `True` when a `julia` executable is on `PATH` (shared helper from `execute.julia_setup`).

#### `find_rxinfer_scripts(base_dir: Union[str, Path], recursive: bool = True) -> List[Path]`
**Description**: Collect `*_rxinfer.jl` scripts (and any `*_config.toml` configs) under `base_dir`.

**Parameters**:
- `base_dir`: Directory to search (Step 12 passes `<render_dir>/rxinfer`)
- `recursive`: Whether to walk subdirectories

**Returns**: List of script paths (`.jl` scripts first, then `.toml` configs).

#### `execute_rxinfer_script(script_path: Path, verbose: bool = False, output_dir: Optional[Path] = None, timeout: int = 300) -> bool`
**Description**: Run one rendered script with
`julia --startup-file=no --project=<this directory> <script>`. `.toml` inputs are
handed to `rxinfer_runner.jl` for an unsupported-input diagnostic.
TOML execution always fails without generating inference results.
The subprocess runs with the shared Julia environment: `GKSwstype=100` headless-GR default (a `GKSwstype` set in the caller's environment wins).

**Parameters**:
- `script_path`: Path to the rendered `.jl` script
- `verbose`: Log the script's stdout on success
- `output_dir`: Directory for execution evidence (`{stem}_stdout.txt`, `{stem}_stderr.txt`, `{stem}_execution_log.json`); defaults to the script's own directory
- `timeout`: Subprocess timeout in seconds

**Returns**: `True` on exit code 0, `False` on non-zero exit, timeout, missing or empty file.

#### `run_rxinfer_scripts(rendered_simulators_dir: Union[str, Path], execution_output_dir: Optional[Union[str, Path]] = None, recursive_search: bool = True, verbose: bool = False) -> bool`
**Description**: Find every RxInfer.jl script below `<rendered_simulators_dir>/rxinfer` and execute
them in sequence.

**Returns**: `True` only if every script succeeded (or none were found).

**Example**:
```python
from pathlib import Path
from gnn.execute.rxinfer import (
    execute_rxinfer_script,
    find_rxinfer_scripts,
    is_julia_available,
    run_rxinfer_scripts,
)

if is_julia_available():
    ok = run_rxinfer_scripts(
        rendered_simulators_dir=Path("output/11_render_output"),
        execution_output_dir=Path("output/12_execute_output"),
        verbose=True,
    )

    for script in find_rxinfer_scripts(Path("output/11_render_output"), recursive=True):
        execute_rxinfer_script(script, verbose=True, timeout=600)
```

### saved Result Helpers (`rxinfer_results.py`)
- `parse_rxinfer_output(output_path: Path) -> Optional[Dict]` — read one saved `free_energy`/named `posteriors` JSON object; unreadable or canonical formats return `None` with contextual diagnosis
- `extract_convergence_metrics(parsed) -> Dict` — existing saved free-energy trajectory and convergence flags
- `summarize_posteriors(parsed) -> Dict` — per-variable saved posterior summaries, including numeric zero and scalar values
- `collect_rxinfer_results(output_dir: Path, model_name=None) -> List[Dict]` — collect saved RxInfer-named JSON and `*simulation_results.json`, each matching path once; canonical artifacts are diagnosed and omitted
- `format_rxinfer_report(results) -> str` — Markdown report over collected saved results

Canonical `rxinfer_simulation_v1` results belong to
[`gnn.analysis.rxinfer.result_ingestion.read_result_object`](../../analysis/rxinfer/result_ingestion.py)
and the [canonical analysis consumers](../../analysis/rxinfer/README.md).
`num_timesteps` is an observation count, not an inference-iteration count;
`model_parameters.inference_iterations` retains the latter identity.
Per-iteration `variational_free_energy`/`vfe_per_iteration` must remain separate
from per-step `expected_free_energy`. Gaussian `beliefs` are posterior means
paired with full per-timestep `posterior_cov` matrices. The saved helper refuses
canonical schema or VFE/covariance fields rather than discarding these identities
and returning an apparently empty success. It does not add a new inference
contract or promote saved helpers into the pipeline.

---

## Dependencies

### Required Dependencies
- Use Julia 1.13.5 for the locked runtime (`Project.toml` compatibility starts at Julia 1.10).
- The [committed environment](Manifest.toml) locks RxInfer 6.4.0 with GraphPPL 5
  and ReactiveMP 7.2. JSON, Distributions and StatsBase also come from this project.

### Internal Dependencies
- `execute.julia_setup` - Shared Julia availability check
- `execute.processor` - Step 12 orchestration (calls into this module per rendered script)
- `render.rxinfer` - Produces the scripts this module executes

---

## Configuration

This module carries no configuration dictionaries of its own. Timeouts and the
framework selection come from Step 12 (`--frameworks`, `timeout` kwarg in
`execute.processor`); the Julia environment is fixed by the committed
`Project.toml` + `Manifest.toml`.

---

## Output Specification

### Output Products
- `simulation_results.json` - Complete inference results (schema `rxinfer_simulation_v1`, written by the rendered Julia script)
- `simulation.log` / `simulation_log.json` - Best-effort runner logs (guarded; absence never fails a run)
- Step 12 folds every run into `output/12_execute_output/summaries/execution_summary.json` and `execution_report.md`

### Output Directory Structure
```
output/12_execute_output/
├── <model>/rxinfer/
│   ├── simulation_results.json
│   ├── simulation.log
│   └── simulation_log.json
└── summaries/
    ├── execution_summary.json
    └── execution_report.md
```

### Result Data Structure
The `rxinfer_simulation_v1` payload carries `schema_version`, `model_name`,
`runtime_metadata` (seed, script SHA256, Julia/RxInfer versions), the observation
and action sequences, per-timestep posterior beliefs, `variational_free_energy`
and convergence flags (`inference_converged`, `vfe_present`). Read the schema
from a generated file rather than from this document; the renderer strategies in
`src/gnn/render/rxinfer/_strategies_*.py` are the source of truth.

---

## Performance Characteristics

Do not treat timing numbers in documentation as current measurements. Julia
start-up and package precompilation dominate the first run; subsequent runs in
the same environment reuse the compiled cache. Read durations from
`summaries/execution_summary.json` after a run.

---

## Error Handling

### RxInfer.jl Execution Errors
1. **Julia Environment Issues**: `julia` missing from `PATH` (`is_julia_available()` returns `False`; Step 12 reports the framework as skipped)
2. **Environment Instantiation**: `setup_environment.jl` fails to `Pkg.instantiate()` the committed Manifest
3. **Script Errors**: the rendered script raises inside `@model`/`infer()`; the process exits non-zero and `execute_rxinfer_script` returns `False`
4. **Timeout**: the subprocess exceeds `timeout` seconds

### Recovery Strategies
- Put Julia 1.13.5 on `PATH` and re-run `julia --startup-file=no --project=src/gnn/execute/rxinfer src/gnn/execute/rxinfer/setup_environment.jl`
- Inspect the stderr captured in the Step 12 log; there is no automatic retry or model simplification

---

## Integration Points

### Orchestrated By
- **Parent Module**: `src/gnn/execute/` (Step 12)
- **Main Script**: `12_execute.py`

### Imports From
- `execute.julia_setup` - Julia availability helper

### Imported By
- `execute.processor` - Main execution integration

### Data Flow
```
render.rxinfer (.jl script) → julia --project=src/gnn/execute/rxinfer → simulation_results.json → Step 12 summaries → Step 16 analysis
```

---

## Maintain both native projects

The default project owns Step 12 and setup validation. The
[inference project](inference/README.md) locks the same packages and loads the
same model definitions through a relative Julia include. Change both together:
resolve the default project with Julia Pkg, then copy its dependencies and
manifest. Do not add a plotting package to either project, because Plots brings
in Qt and FFmpeg binaries with open advisories (see
[SECURITY.md](../../../../SECURITY.md#open-julia-package-advisories)). Draw
figures in Step 16. Qualify both against `test_models.jl` before and after packaging.

## Testing

### Test Files
- `tests/execute/test_execute_overall.py` - Execute module tests (includes framework selection)
- `tests/pipeline/test_pomdp_gridworld_cross_framework.py` - Cross-framework contract including RxInfer.jl
- `tests/render/test_rxinfer_*.py` - Renderer-side contracts for the scripts this module executes

### Test Commands
```bash
uv run --extra dev python -m pytest tests/execute/test_execute_overall.py \
    tests/pipeline/test_pomdp_gridworld_cross_framework.py -v

# With coverage
uv run --extra dev python -m pytest tests/execute/test_execute_overall.py \
    --cov=src/gnn/execute/rxinfer --cov-report=term-missing
```

---

## MCP Integration

This submodule registers no MCP tools of its own. The parent module
(`src/gnn/execute/mcp.py`) exposes `process_execute`, `execute_gnn_model`,
`execute_pymdp_simulation`, `check_execute_dependencies` and
`get_execute_module_info`; RxInfer.jl scripts are reached through
`process_execute` with the `rxinfer` framework selected.

---

## Development Guidelines

### Adding New RxInfer.jl Features
1. Update execution logic in `rxinfer_runner.py`
2. Change the generated Julia in `src/gnn/render/rxinfer/` (this module only runs what the renderer emits)
3. Update `Project.toml`/`Manifest.toml` together and re-run `setup_environment.jl`
4. Add or extend tests in `tests/execute/` and `tests/render/`

---

## Troubleshooting

### Common Issues

#### Issue 1: "Julia not found in PATH"
**Symptom**: Step 12 reports the RxInfer.jl framework as skipped
**Cause**: Julia not installed or not in system PATH
**Solution**: Put Julia 1.13.5 on `PATH`.

#### Issue 2: "RxInfer.jl package not available"
**Symptom**: `using RxInfer` fails inside the script
**Cause**: Committed environment not instantiated
**Solution**: `julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using Pkg; Pkg.instantiate()'`

#### Issue 3: Script exits non-zero
**Symptom**: `execute_rxinfer_script` returns `False`
**Cause**: The rendered model raised during `infer()`; there is no fallback path
**Solution**: Re-run with `verbose=True`, read the captured stderr, fix the GNN specification or renderer

---

## Version History

### Current Version: [pyproject.toml](../../../../pyproject.toml) (canonical)

**Features**:
- RxInfer.jl script discovery and subprocess execution under the committed project
- Genuine `@model` + `infer()` variational message-passing inference
- Result parsing helpers in `rxinfer_results.py`

**Known Limitations**:
- Requires a local Julia runtime
- Offline batch inference only (no online active inference)

---

## References

### Related Documentation
- [Execute Module](../AGENTS.md) - Parent execute module
- [RxInfer.jl Render](../../render/rxinfer/AGENTS.md) - RxInfer.jl code generation
- [RxInfer.jl Documentation](https://docs.rxinfer.com/stable/) - Official RxInfer.jl docs

### External Resources
- [Julia Language](https://julialang.org/)
- [Message Passing](https://en.wikipedia.org/wiki/Belief_propagation)

---

**Last Updated**: 2026-10-20
**Maintainer**: Execute Module Team
**Status**: ✅ Production Ready
