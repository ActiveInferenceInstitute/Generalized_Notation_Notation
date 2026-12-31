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
python -m gnn.extract FILE [--strict|--no-strict] [--strict-probabilities] [--compact]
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
- **Failure**: the error envelope `{"status": "error", "error": {"code", "message", "line", "section"}}`. Structured codes come from the extractor (e.g. `GNN-E002` shape or order contradictions, `GNN-E006` parameter-parse failures, `GNN-E007` probability violations); a bare failure uses `GNN-E000`.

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

File extraction resolves `@file(...)` tables relative to the specification.
When a caller already holds a snapshot, it can use
`extract_pomdp_from_content(text, matrix_file_root=path.parent, on_error="collect")`
to keep the same file boundary and receive structured diagnostics. Without
a root, content extraction refuses file references. The CLI and API parse
commands report failed parameter reads and omit an incomplete POMDP.

The `OnErrorMode` literal (`"lenient"`, `"raise"`, `"collect"`) controls how extraction errors surface; `extract_to_json` maps `raise` failures into the error envelope.

Opt-in strict probability and dimension contract (`strict_probabilities=True`, requires `strict_validation=True`; implemented in `pomdp_stochastic.py`): `A`/`A_*` columns summed over the observation axis and `B`/`B_*` conditionals summed over the next-state axis equal 1 within `probability_atol` (default `1e-6`), `D`/`D_*` priors are probability vectors, entries are finite and non-negative outside the log-preference `C`, and `D`/`C` lengths match `num_states`/`num_observations`. The supported rank-three `B` layouts are `(next, previous, action)`, `(action, next, previous)`, and `(action, previous, next)`. A `b_tensor_order` model parameter declares the stored layout. Without it, probability checks admit a shape-compatible order with unit mass. Violations raise `GNN-E007` (probability) or `GNN-E002` (dimension) under `on_error="raise"`, are returned with the spec under `"collect"`, and are logged under `"lenient"`. It is off by default because several shipped fixtures, including rounded `0.33333` priors, do not meet it; `tests/gnn/test_pomdp_extractor_strict_probabilities.py` pins that census. `python -m gnn.extract FILE --strict-probabilities` applies it with `on_error="raise"`.

### Action-conditioned observations

For a single hidden state factor, declare a rank-three likelihood in
`ModelParameters`. In this example the sensor has two settings, two possible
outcomes and three states.

```text
## StateSpaceBlock
s[3,1,type=float]
o[2,1,type=int]
u[2,1,type=int]
A[2,2,3,type=float]

## ModelParameters
a_tensor_order: action_observation_state

## InitialParameterization
A={((0.9,0.2,0.4),(0.1,0.8,0.6)),((0.4,0.7,0.8),(0.6,0.3,0.2))}
```

`A[a,o,s]` gives the probability of outcome `o` at state `s` under action
`a`. At state zero, changing the sensor from 0 to 1 changes the probability
of outcome zero from 0.9 to 0.4. Although both axes have width two, only
the observation axis is summed for each fixed action and state.

The extractor preserves the nested values. In `matrix_provenance["A"]`,
`stored_order` is `action_observation_state`, `declared_order` is
`["action", "observation", "state"]` and `observation_axis` is 1 (zero-based).
`shape` records the literal shape and `declared_shape` records the numeric
declaration when supplied. A consumer needs explicit support for this
three-dimensional layout. Extraction alone does not qualify a backend.

With `strict_validation=True`, the extractor checks the complete rectangular
shape against the declaration and model dimensions. A missing, unsupported
or conflicting order for this layout produces `GNN-E002`. Every conditional
must be finite, nonnegative and sum to 1 within `probability_atol`, with
violations reported as `GNN-E007`. Use `on_error="collect"` for located
diagnostics or `on_error="raise"` for immediate failure. For a failing CLI
exit code use `--strict-probabilities`, which also checks the other tensors.

Rank-two likelihoods, named factor slices such as `A_m0`, and observation-first
likelihoods over multiple declared hidden factors retain their existing
observation axis 0 and opt-in probability checks. No order is inferred from
matching extents or a convenient unit sum.

## Related Documentation

- [Bridge contract](../../../docs/other/fep_lean/bridge-contract.md) — FEP_Formal ↔ GNN contract; §13 cites this module as the render route.
- [POMDP extraction overview](../../../docs/gnn/integration/gnn_implementation.md)
