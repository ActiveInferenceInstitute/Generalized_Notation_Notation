# JAX Renderer Specification

## Overview

The `render.jax` submodule implements Step 11 (Render) backend support for generating **JAX-based Python scripts** from parsed GNN specifications.

This specification defines:

- the stable public API exported by `src/gnn/render/jax/__init__.py`,
- the input contract for `gnn_spec`,
- output artifacts and success criteria,
- dependency expectations for generated scripts.

## Public API

`src/gnn/render/jax/__init__.py` exports exactly:

- `render_gnn_to_jax(gnn_spec: Dict[str, Any], output_path: Path, options: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, List[str]]`
- `render_gnn_to_jax_pomdp(gnn_spec: Dict[str, Any], output_path: Path, options: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, List[str]]`
- `render_gnn_to_jax_combined(gnn_spec: Dict[str, Any], output_path: Path, options: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, List[str]]`
- `render_gnn_to_jax_factorized(gnn_spec: Dict[str, Any], output_path: Path, options: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, List[str]]`

No other functions are part of the supported surface unless re-exported there.

### Kronecker-factorized specs (MAJ-02)

Specs declaring per-factor matrices (`A_fN`/`B_fN`/`C_fN`/`D_fN` in
`structured_pomdp.matrices`, >= 2 factors) are detected by
`jax_renderer._is_factorized_spec` and routed to
`render_gnn_to_jax_factorized` even when `render_gnn_to_jax` is called
directly. Each transition is embedded as `B_fN[next, previous, action]`.
The renderer resolves each factor's declared order and retained source
layout before using the global default. This matters when the number of
actions equals the number of states. It checks the probability mass over
next states for every previous state and action. Passive factors receive a
singleton action axis.

The script calls `execute.jax.kronecker_factorized.run_factorized_active_inference`.
The joint state space (`prod(factor_sizes)`) is reported in the results but
never allocated. The script resolves the repository root via
`GNN_PROJECT_ROOT` (or upward walk), writes
`simulation_results.json` with schema `jax_kronecker_factorized_v1` under
`GNN_OUTPUT_DIR`, and is executed by Step 12 like any other rendered script.
`options` may carry `seed` and `action_precision` (defaults 42 / 4.0).

## Inputs

### `gnn_spec`

The renderer expects `gnn_spec` as a parsed dictionary, typically produced by earlier pipeline steps.

It supports multiple internal shapes for extracting \(A, B, C, D\) via `jax_spec_extract._extract_gnn_matrices`, including:

- POMDP-extractor style dicts with `model_parameters` and `initialparameterization`
- JSON export style dicts with `statespaceblock` and `raw_sections["InitialParameterization"]`
- older parsed dicts with `variables` and `InitialParameterization`

Complete `model_parameters` + `initialparameterization` inputs admit lists,
tuples, and numeric NumPy arrays without mutating the caller. Explicit
canonicalization failures propagate to a failed render before any output is
written; authored matrices are never replaced after failed admission.

Supplied existing braced literals are parsed strictly, including nested transition
tensors. Malformed or ragged literals fail rather than receiving padded rows or
recovery values. Supplied existing tables must match their declared dimensions;
`A` columns, each action's `B` columns, and `D` must contain finite nonnegative
probabilities with unit mass under the existing canonical rounding tolerance.
`C` is a finite real payoff vector and may contain negative preferences. Optional
`E` in complete canonical inputs retains the shared action-prior validation.

Historical dimension-based defaults for partial inputs remain compatible. The
complete-model value-preservation checks do not certify those defaults as
authored scientific parameters.

In partial inputs, an absent `A`, `B`, `C` or `D` retains its dimension-based
default. A present table must be an ordered list, tuple or numeric NumPy array
with rank 2 for `A`, rank 2 or 3 for `B`, and rank 1 for `C`/`D`. A passive
rank-2 `B` receives one action axis. Valid tables are copied without changing
the caller's values or array flags, then undergo the existing real, finite,
probability and coherent-axis checks. Malformed tables and non-dictionary
parameter collections fail before creating directories or writing artifacts;
an invalid present table cannot be replaced by a dimension-based default.

### `output_path`

- Must be a file path (typically ending in `.py`).
- Parent directories are created if missing.
- The function writes exactly one file per call and returns that path in `generated_files`.

### `options`

`options` is an optional dict passed through to the generator. Callers should not rely on specific keys unless explicitly documented by the implementation.

## Outputs

Each API call writes a single Python script to `output_path`:

- **General model**: pure JAX + NumPy
- **POMDP solver**: JAX; optional Optax import with explicit "continue without Optax" behavior in generated code
- **Combined model**: JAX + Flax + Optax

Saved scripts use UTF-8. When the general categorical model runs as a program,
it configures its native `TextIOWrapper` stdout/stderr streams to UTF-8 before
printing diagnostics, including authored Unicode model names and paths. Model
imports leave the caller's streams unchanged, and text captures such as
`StringIO` retain their existing behavior. Its saved result JSON also uses UTF-8.
This boundary matches the executor's existing UTF-8 byte decoding; it does not
change the execution environment, numerical algorithms or deadline handling.

Step 11 may place these scripts under:

`output/11_render_output/<model_name>/jax/` (organization handled by the parent render processor).

## Dependencies

### Module runtime (render-time)

- Python: **3.12+** (repo policy)
- `numpy`

### Generated script runtime

- `jax`, `jaxlib` (required)
- `numpy`
- `optax` (required for combined model; optional for the POMDP solver, which records when Optax helpers are unavailable)
- `flax` (required for combined model)

## Non-goals

- This module does not define a thin orchestrator; Step 11 orchestration is handled by `src/gnn/11_render.py` calling `render.process_render`.
- `src/gnn/render/jax/templates/` is not part of the active code-generation path unless the implementation is explicitly refactored to use it.
