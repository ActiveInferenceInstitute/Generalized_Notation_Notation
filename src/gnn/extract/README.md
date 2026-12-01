# Extract Module

Headless extraction of POMDP state spaces from GNN specification files, with a versioned JSON envelope contract suitable for machine consumption by external tools.

## Module Structure

```
src/gnn/extract/
├── __init__.py            # JSON envelope facade: extract_to_json, main (schema 1.0.0)
├── pomdp_extractor.py     # POMDP/state-space extraction (stdlib-only)
├── model_kinds.py         # Model-kind taxonomy and detection (stdlib-only)
├── __main__.py            # python -m gnn.extract entry point
├── README.md              # This documentation
└── AGENTS.md              # Agent scaffolding documentation
```

## Cross-Repo Note

This module is **bridge-pinned**: the FEP_Formal bridge `verify-document` operation imports `gnn.extract.pomdp_extractor.extract_pomdp_from_file` as its render route for reading emitted GNN documents. The bridge contract (`docs/other/fep_lean/bridge-contract.md`, §13) cites this import path; do not move or rename it without updating the FEP_Formal checkout and re-pinning source custody.

## Usage

### Headless CLI (documented entry point)

```bash
python -m gnn.extract FILE [--strict|--no-strict] [--compact]
```

- Success: prints the extracted state-space payload JSON, exit code 0.
- Failure: prints the error envelope JSON, exit code 1.

### Programmatic

```python
from gnn.extract import extract_to_json

json_text = extract_to_json("input/gnn_files/example.gnn", strict_validation=True)
```

### Model kinds

```python
import json

from gnn.extract import extract_to_json
from gnn.extract.model_kinds import model_kinds_from_extraction

payload = json.loads(extract_to_json("input/gnn_files/discrete/actinf_pomdp_agent.md"))
kinds = model_kinds_from_extraction(payload)  # frozenset({ModelKind.FLAT})
```

`gnn.extract.model_kinds` is the stdlib-only owner of the model-kind taxonomy;
`gnn.render.pomdp_contract` re-exports `ModelKind` and the detectors unchanged.

`extract_to_json(path, *, strict_validation=True, on_error="lenient", compact=False, strict_probabilities=False) -> str` always returns a JSON string and never raises:

- **Success**: the JSON object is `POMDPStateSpace.to_dict()` (no `status` key). `compact=True` emits `separators=(",", ":")` with no indentation; the default emits `indent=2`.
- **Failure**: the error envelope `{"status": "error", "error": {"code", "message", "line", "section"}}`. Structured codes come from the extractor (e.g. `GNN-E002` shape contradictions, `GNN-E006` parameter-parse failures, opt-in `GNN-E007` probability violations); a bare failure uses `GNN-E000`.

## Extraction Details

`pomdp_extractor.py` is stdlib-only at module scope: no GNN pipeline imports, no third-party dependencies. It parses the GNN text directly and produces a `POMDPStateSpace` describing:

- State factors, observation modalities, and control factors with dimensions.
- Matrices A, B, C, D/E with nested shapes and per-matrix provenance (parameter-parse failures are recorded in `matrix_provenance` in every `on_error` mode — never silently dropped).
- Continuous-model support (`x, F, H, Q, R` parameters) with the family (`finite` / `continuous`) reported in the payload.
- Model name and annotation when present.
- Optional `time` and `equations` strings containing the authored section bodies.
  Extraction trims enclosing whitespace and preserves internal text. These
  additive fields retain source metadata; equations are not evaluated as code.

The renderer conversion preserves these fields. Generic JAX uses the Time
declaration to distinguish one-observation static conditioning from dynamic
filtering; passive models emit no selected actions or control objective. JAX
HMM output is filtering, not backward smoothing. The typed-object renderer
adapter preserves structured Time and Equations metadata as well. For passive
two-dimensional B without C, it records the neutral compatibility C vector as
`passive_model_adapter` provenance with the `passive_model_zero_preferences`
adapter note, matching file extraction without changing the authored model.

The `OnErrorMode` literal (`"lenient"`, `"raise"`, `"collect"`) controls how extraction errors surface; `extract_to_json` maps `raise` failures into the error envelope.

Opt-in strict probability and dimension contract (`strict_probabilities=True`, requires `strict_validation=True`; implemented in `pomdp_stochastic.py`): `A`/`A_*` columns summed over the observation axis and `B`/`B_*` conditionals summed over the next-state axis equal 1 within `probability_atol` (default `1e-6`), `D`/`D_*` priors are probability vectors, entries are finite and non-negative outside the log-preference `C`, and `D`/`C` lengths match `num_states`/`num_observations`. The supported rank-three `B` layouts are `(next, previous, action)`, `(action, next, previous)`, and `(action, previous, next)`. A `b_tensor_order` model parameter declares the stored layout. Without it, probability checks admit a shape-compatible order with unit mass. Violations raise `GNN-E007` (probability) or `GNN-E002` (dimension) under `on_error="raise"`, are returned with the spec under `"collect"`, and are logged under `"lenient"`. It is off by default because several shipped fixtures, including rounded `0.33333` priors, do not meet it; `tests/gnn/test_pomdp_extractor_strict_probabilities.py` pins that census. `python -m gnn.extract FILE --strict-probabilities` applies it with `on_error="raise"`.

## Related Documentation

- [Bridge contract](../../../docs/other/fep_lean/bridge-contract.md) — FEP_Formal ↔ GNN contract; §13 cites this module as the render route.
- [POMDP extraction overview](../../../docs/gnn/integration/gnn_implementation.md)
