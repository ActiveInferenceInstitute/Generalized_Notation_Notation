# Extract Module Specification

## Overview
Headless POMDP extraction from GNN specification files behind a versioned, never-raising JSON envelope (schema 1.0.0). Stdlib-only at module scope, so `python -m gnn.extract` runs without the full pipeline stack.

## Components
- `__init__.py` - The entire public surface: `extract_to_json(path, *, strict_validation=True, on_error="lenient", compact=False, strict_probabilities=False) -> str` (success payload is `POMDPStateSpace.to_dict()` with no `status` key; failure is the `{"status": "error", "error": {...}}` envelope; never raises) and `main(argv=None) -> int` (CLI wrapper, exit 0 on success / 1 on failure)
- `pomdp_extractor.py` - Stdlib-only extractor: `POMDPExtractor`, `POMDPStateSpace` (payload versioned via `extraction_schema_version`), `extract_pomdp_from_file` / `extract_pomdp_from_content` (overloaded for optional structured-error collection), `canonicalize_pomdp` (canonical B order `next_state, previous_state, action`), `GNNExtractionError` (codes such as `GNN-E002`, `GNN-E006`, opt-in `GNN-E007`, bare `GNN-E000`), `ON_ERROR_MODES` (`lenient` / `raise` / `collect`); heavy pipeline imports stay lazy inside call paths
- `pomdp_stochastic.py` - Stdlib-only `stochastic_diagnostics(space, *, atol=1e-6)` for the opt-in strict probability/dimension contract (`GNN-E007` probability, `GNN-E002` dimension); never mutates the payload
- `model_kinds.py` - Stdlib-only model-kind taxonomy and detection: `ModelKind`, `MODEL_KIND_PRECEDENCE`, `detect_model_kinds` / `detect_model_kind` (typed fields only), `detect_pomdp_space_model_kind(s)`, and `model_kinds_from_extraction` / `extraction_spec_view` for a `POMDPStateSpace.to_dict()` payload; `gnn.render.pomdp_contract` re-exports the same objects
- `continuous_spec.py` - Validated linear-Gaussian specifications (`ContinuousSpec`, `FactoredContinuousSpec`, `extract_continuous_spec`, `extract_factored_continuous_spec`, `extract_multi_agent_continuous_specs`). It imports NumPy at module scope and is loaded only when a continuous model is read; `gnn.render.continuous_common` re-exports the same objects. Nothing in this package imports `gnn.render`.
- `__main__.py` - Preserves the documented headless entry `python -m gnn.extract FILE [--strict|--no-strict] [--strict-probabilities] [--compact]`
- `mcp.py` - Single `extract_pomdp` MCP tool (`extract_pomdp_mcp`, `register_tools`): thin wrapper over `extract_to_json` returning the versioned payload or the error envelope with `success: false`

## Cross-Repo Pin
The FEP_Formal bridge `verify-document` operation imports
`gnn.extract.pomdp_extractor.extract_pomdp_from_file` as its render route
(bridge contract `docs/other/fep_lean/bridge-contract.md`). The pin record
(`specs/gnn-bridge-w2-source-custody/source-pin.json`) lives in the FEP_Formal
checkout, not here: any move or rename of that import path must be coordinated
across both checkouts. The CLI `gnn extract FILE` subcommand also calls
`extract_to_json` (wired in `src/gnn/cli/__init__.py`).

## Invariants
- Module scope of `__init__.py` and `pomdp_extractor.py` imports only the standard library; the extractor module is imported lazily inside the call path.
- The public surface is exactly `__all__ = ["extract_to_json", "main"]`; extractor functions are importable by path only.
- `extract_to_json` always returns a JSON string; every failure path serializes the error envelope, and parameter-parse failures are recorded in `matrix_provenance` in every `on_error` mode.
- Opt-in strict probability and dimension contract (`strict_probabilities=True`, requires `strict_validation=True`; implemented in `pomdp_stochastic.py`): `A`/`A_*` columns summed over the observation axis and `B`/`B_*` conditionals summed over the next-state axis equal 1 within `probability_atol` (default `1e-6`), `D`/`D_*` priors are probability vectors, entries are finite and non-negative outside the log-preference `C`, and `D`/`C` lengths match `num_states`/`num_observations`. Ambiguous (doubly stochastic) main-`B` orientation admits either the canonical or the action-outer next-state axis. Violations raise `GNN-E007` (probability) or `GNN-E002` (dimension) under `on_error="raise"`, are returned with the spec under `"collect"`, and are logged under `"lenient"`. It is off by default because several shipped fixtures (rounded `0.33333` priors, an `(action, next, previous)` B layout) do not meet it; `tests/gnn/test_pomdp_extractor_strict_probabilities.py` pins that census.
- Envelope schema version 1.0.0: additive keys only, no changes to the `status`/`error` shapes. The payload carries `gnn_section` (the raw `## GNNSection` value), so `model_kinds_from_extraction(payload)` equals `detect_pomdp_space_model_kinds(space)`.
- Bracketed parameter literals evaluate to lists at every depth; the trailing-comma spelling `{(a,b),}` is a 1xN matrix and `{(a,b)}` a vector.
- Numeric braced `InitialParameterization` values (`name={...}`, spaces around `=` allowed, over any number of lines) are read with `gnn.schemas.matrix_literal.parse_matrix_literal` against their `StateSpaceBlock` declaration, the reader the Markdown parser and `gnn.schema` use: a declared vector stays a vector and a declared 1xN matrix stays a matrix. `#` comments inside a literal end at the line, so rows after a commented row are kept; non-numeric braced values keep the structured-literal handling and its `GNN-E006` failures.
- `model_kinds.py` imports only the standard library and never imports `gnn.render`.

## Key Exports
```python
from gnn.extract import extract_to_json, main
```

## Receipts
```bash
uv run --extra dev python -m pytest tests/cli/test_cli_extract.py \
  tests/gnn/test_pomdp_extractor_counts.py tests/gnn/test_pomdp_extractor_errors.py \
  tests/gnn/test_pomdp_extractor_isolation.py tests/gnn/test_pomdp_extractor_orientation.py \
  tests/gnn/test_pomdp_extractor_continuous.py tests/extract/test_extract_mcp_tools.py \
  tests/extract/test_model_kinds_leaf.py -q
```

---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
