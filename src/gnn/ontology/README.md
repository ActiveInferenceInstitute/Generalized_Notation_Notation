# Ontology Module

This module validates GNN model ontology annotations against the Active Inference ontology term set and writes per-file compliance reports.

## Module Structure

```
src/gnn/ontology/
├── __init__.py                    # Module exports and convenience wrappers
├── README.md                      # This documentation
├── mcp.py                         # MCP tool registration
├── processor.py                   # Core ontology processing
├── utils.py                       # Module metadata helpers
└── act_inf_ontology_terms.json   # Active Inference ontology terms
```

### Utility exports

`gnn.ontology.__all__` includes the utility surface: `get_module_info`, `get_ontology_processing_options`, `get_mcp_interface`, plus the annotation dataclass `ParsedAnnotation` and the suggestion tuning constant `SUGGESTION_MAX_DISTANCE`.

### Module Integration Flow

```mermaid
flowchart LR
    subgraph "Pipeline Step 10"
        Step10[10_ontology.py Orchestrator]
    end

    subgraph "Ontology Module"
        Processor[processor.py]
        Utils[utils.py]
    end

    subgraph "Input Source"
        Step3[Step 3: GNN]
    end

    subgraph "Downstream Steps"
        Step11[Step 11: Render]
        Step13[Step 13: LLM]
        Step16[Step 16: Analysis]
    end

    Step10 --> Processor
    Processor --> Utils


    Processor -->|Ontology Terms| Step13
```

## Core Components

### Ontology Processing Functions

#### `process_ontology(target_dir: Path, output_dir: Path, verbose: bool = False, **kwargs) -> bool`
Main pipeline entry point (`processor.py`), called by `10_ontology.py`. Discovers GNN files, parses each file's `ActInfOntologyAnnotation` section, validates the annotations against `act_inf_ontology_terms.json`, and writes reports.

Consumed `**kwargs`: `strict_validation` (default `False`), `recursive` (default `True`), `ontology_terms_file` (default `src/gnn/ontology/act_inf_ontology_terms.json`).

**Returns:** `bool` — success status.

#### `parse_gnn_ontology_section(content: str) -> Dict[str, Any]`
Extracts the ontology annotation section from GNN Markdown content.

Within `## Ontology`, `## ActInfOntologyAnnotation`, or the spaced
`## ActInf Ontology Annotation` spelling (heading whitespace is not
significant, and the heading is case-insensitive), the case-insensitive
`Concept`, `Relation`, `Property` and `Annotation` colon labels (including their
plural forms) keep their complete value. For example, `Annotation: s=HiddenState`
produces the mapping `s=HiddenState`, and `Annotation: HiddenState` produces a
bare-term annotation. Unlabeled mappings such as `s=HiddenState` remain supported.
Other sections are excluded; unrecognized colon labels retain the existing bare
mapping behavior when their line contains `=`.

#### `load_defined_ontology_terms(ontology_terms_file: Path | None = None, *, search_paths: Sequence[Path] | None = None) -> Dict[str, Any]`
Loads the ontology term dictionary (default: bundled `act_inf_ontology_terms.json`). An explicit file is authoritative and fails closed; the optional `search_paths` keyword is a dependency-injection hook for tests and alternate installs (warn-and-continue on misses, then built-in defaults).

#### `parse_annotation(annotation: str) -> ParsedAnnotation`
Parses a single annotation string such as `A=LikelihoodMatrix` into a `ParsedAnnotation` NamedTuple (`key`, `value`, `comment`) — still a 3-tuple, so positional unpacking keeps working.

#### `validate_annotations(annotations: List[str], ontology_terms: Dict[str, Any] | OntologyTermIndex | None = None, *, ontology_bridge: Dict[str, Any] | None = None) -> Dict[str, Any]`
Validates annotation strings against the known term set (case-insensitive match). Returns valid/invalid annotations plus correction suggestions via Levenshtein-distance matching. A single lookup serves exact matches and suggestions for the entire request.

#### `process_gnn_ontology(gnn_file: str, ontology_terms: Dict[str, Any] | OntologyTermIndex | None = None) -> Dict[str, Any]`
Reads a single GNN file, parses its ontology section, and validates the annotations. Delegates to `analyze_ontology_content`.

#### `analyze_ontology_content(content: str, ontology_terms: Dict[str, Any] | OntologyTermIndex | None = None) -> Dict[str, Any]`
Single pure entry point: parse GNN content + load terms + validate annotations, returning `{"ontology_data", "validation_result", "ontology_terms"}`. Shared by `process_gnn_ontology` and `OntologyProcessor.process_ontology`.

#### `suggest_terms(annotations: List[str], ontology_terms: Dict[str, Any] | OntologyTermIndex | None = None, *, max_distance: int = 3) -> List[Dict[str, Any]]`
Returns `{"annotation", "suggested_term", "description", "distance"}` rows in
input order, then case-folded vocabulary order. Containment in either direction
scores zero, including an exact match. Otherwise only terms within
`max_distance` are returned. The scorer skips impossible length differences
and stops when no prefix can stay within the edit limit. The validation API
requests suggestions only for unknown values and omits the distance field.

#### `summarise_coverage(validation_result: Dict[str, Any]) -> str`
Renders a `validate_annotations` result as a compact coverage line (e.g. `"3/4 annotations valid (coverage 75.0%); 1 suggestion"`).

#### `build_ontology_terms(terms, *, descriptions=None, uris=None) -> Dict[str, Any]`
Builds a normalized ontology-terms dictionary in memory (the shape `load_defined_ontology_terms` returns) without writing a JSON file. Rejects empty names, exact duplicates, and case-folded duplicates (e.g. `["A", "a"]`) to uphold the case-insensitive lookup invariant.

#### `generate_ontology_report_for_file(gnn_file: Path, output_dir: Path, *, ontology_terms: Dict[str, Any] | None = None) -> Dict[str, Any]`
Writes `<file_stem>_ontology_report.json` for a single GNN file.

#### `validate_ontology_terms(terms: List[str] | str | None = None) -> bool`
Convenience boolean validator for terms/annotations.

### Convenience Classes

#### `OntologyProcessor`
Wraps `process_ontology()` (content-based) and `validate_terms()`.

#### `OntologyValidator`
Exposes `validate(annotations)`, `validate_ontology(content)`, and `check_consistency(annotations)` for quick boolean checks.

#### `OntologyTermIndex`
Prebuilt case-insensitive index over a vocabulary for batch callers: `OntologyTermIndex(terms)`, `.from_file(path)`, or `.from_names(...)`; then `lookup(value)`, `known_terms()`, `validate(annotations)`, `suggest(annotations)`, `len()`, and `in` checks.

Use one index for a fixed vocabulary across many models. Step 10 does this once
per directory run. The analysis and report functions accept either a dictionary
or an index. Both forms return ordinary dictionaries with the same fields.
Construct a new index when the vocabulary changes.

```python
from gnn.ontology import OntologyTermIndex, analyze_ontology_content

index = OntologyTermIndex.from_file()
for name in ("HiddenState", "HidenState"):
    result = analyze_ontology_content(f"## Ontology\ns={name}\n", index)
    print(result["validation_result"]["suggestions"])
```

### Active Inference Ontology

#### Core Concepts
- **States**: Hidden states, observations, actions
- **Matrices**: A, B, C, D matrices and their roles
- **Processes**: Inference, learning, planning
- **Measures**: Free energy, surprise, uncertainty

## Compare a formal exchange with the installed ontology

Given an Active Inference Ontology `active-inference-ontology/formal-exchange/v1`
file, run the read-only [comparison](exchange.py) from a source checkout.
The second command uses the FEP_Formal fixture if both repositories are siblings.

```bash
PYTHONPATH=src python -m gnn.ontology.exchange formal-exchange.json
PYTHONPATH=src python -m gnn.ontology.exchange ../fep_formal/specs/ontology-bridge/fixtures/formal-exchange.json
```

The CLI prints deterministic JSON. Exit `0` means the checked fields agree.
Exit `1` includes sorted `differences` and `provenance_mismatches`. Exit
`2` sends a diagnostic to stderr for invalid input or inconsistent local data.
The Python API returns an immutable report and raises `ValueError` or `OSError`
for invalid or unreadable files.

```python
from pathlib import Path
from gnn.ontology.exchange import compare_exchange

report = compare_exchange(Path("formal-exchange.json"))
print(report.matches, report.pinned_labels, report.pinned_resolved)
for change in report.differences:
    print(change.label, change.kind, change.pinned, change.candidate)
```

The [frozen survey](act_inf_ontology_terms.json) has 64 labels. The [pin](ontology-pin.json)
resolves 17 of them to published IDs. Each `gnn.declared` entry must agree
exactly with that ID or explicit `null`. For example, `LikelihoodMatrix` with
`null` gives `changed` from `term-likelihood`. An omitted `ActionFactor1`
gives `missing` even though its pinned ID is `null`. A new label gives
`unexpected`. Local functional extensions, URI metadata and spelling
suggestions play no part in this comparison.

The checker verifies the packaged bridge, compares the release and vocabulary
digest, and compares the bridge, source and export digests in `owners_sha256`.
`declared_revision` records the producer's GNN revision. `ontology_commit`
identifies the ontology pin. Neither revision is fetched. The input hash
identifies the exact file. Other owner digests are checked for syntax only.

Use a UTF-8 JSON file up to 256 KiB. The interchange profile uses labels
matching `[A-Z][A-Za-z0-9]+`, canonical `term-…` IDs, and integer JSON numbers.
Duplicate keys at any depth and case-folded label collisions are errors.
The comparison checks the envelope and GNN binding. The producer retains
responsibility for validating term cards, conventions and numerical examples.
A match alone establishes no theorem or model equivalence.

## Review unresolved labels

Use `suggest_declared_label_alignments()` from [the bridge](bridge.py) to
inspect possible matches. For each unresolved label, the score is the
Jaccard similarity of the concept and term tokens plus 0.5 for a family
anchor. A family anchor can score even when it shares no tokens with the
label. The scan skips other disjoint pairs and orders positive scores by
descending value, breaking ties by term name.

`summarize_ontology_coverage()` uses the same pass over the vocabulary to
count eligible terms and group unresolved labels. A suggestion leaves its
label unresolved. Only the pinned bridge supplies resolved identifiers.

## Free energy functionals

Bind each objective to a separate variable. The variable name alone cannot
identify the functional. Here `J` denotes the full generalized objective.

```markdown
## ActInfOntologyAnnotation
F=VariationalFreeEnergy
G=ExpectedFreeEnergy
J=GeneralizedFreeEnergy
```

| Label | Inputs to record for scientific comparison |
| --- | --- |
| VariationalFreeEnergy | Observations, generative model and variational beliefs. Minimization tightens an upper bound on negative log evidence. |
| ExpectedFreeEnergy | Policy, horizon, predicted states, likelihood, preferences, information terms and sign. A linear payoff and a log preference require an explicit mapping. |
| GeneralizedFreeEnergy | Boundary between observed and future outcomes, candidate state laws, likelihood, outcome priors, policy weights and policy prior. Generalized coordinates describe a separate concept. |

The [manuscript derivation](../../../docs/manuscript/02_system_context.md#when-two-future-contributions-coincide)
explains when a future contribution reduces to an EFE term. For a numerical
counterexample use a perfect binary sensor with uniform prediction and
uniform preferences. The predictive EFE is zero. A candidate concentrated
on one state has complexity and risk of one bit each, giving two bits
for that GFE contribution. Both ambiguities vanish. This calculation
illustrates [Parr and Friston (2019), equation 20](https://doi.org/10.1007/s00422-019-00805-w).

```python
from gnn.ontology import validate_annotations

result = validate_annotations(["J=GeneralizedFreeEnergy", "G=ExpectedFreeEnergy"])
j = result["matched_terms"]["J"]
assert j["energy_functional"]["id"] == "term-generalized-free-energy"
assert j["ontology_status"] == "not_declared"
```

The default profile accepts 65 labels. The audited survey still contains
64 and does not declare GFE. Step 10 reports its original `ontology_id`
and `ontology_status` independently of the additive `energy_functional`
record. The latter exposes the abbreviation, term and identifier only
for a named functional. Its ID is null unless the selected ontology
catalogue contains the expected published name and ID. Explicit vocabulary
files stay authoritative. Conflicting annotations on one key fail validation.
No renderer gains a numerical GFE implementation through these labels.

## Usage Examples

### Basic Ontology Processing

```python
from pathlib import Path
from gnn.ontology import process_ontology

success = process_ontology(
    target_dir=Path("models/"), output_dir=Path("ontology_output/"), verbose=True
)
```

### Annotation Validation

```python
from gnn.ontology import validate_annotations, load_defined_ontology_terms

terms = load_defined_ontology_terms()
result = validate_annotations(["A=LikelihoodMatrix", "B=TransitionTensor"], terms)
print(result["invalid_annotations"])   # misspellings land here
print(result.get("suggestions", {}))   # nearest-term suggestions
```

### Single-File Processing

```python
from gnn.ontology import process_gnn_ontology

result = process_gnn_ontology("input/gnn_files/discrete/simple_mdp.md")
print(result["success"], result.get("validation_result", {}))
```

## Integration with Pipeline

`10_ontology.py` calls `process_ontology()` only. It reads GNN files (preferably step-3 output) and writes validation reports to the step-10 output directory.

### Output Structure
```
output/10_ontology_output/
├── ontology_results.json                          # Aggregate summary across processed files
└── <model>_ontology_report.json                   # One per processed model
```

## Configuration

No module-level configuration file. Options are passed as `**kwargs` on `process_ontology()` (`ontology_terms_file`, `strict_validation`, `recursive`); correction suggestions are computed with Levenshtein distance in `processor.py`.

## Error Handling

Entry points catch failures internally and return error/status dicts instead of raising. A missing or malformed terms file falls back to the bundled `act_inf_ontology_terms.json`; unreadable GNN models are skipped and logged while remaining files are processed.

## Testing and Validation

Tests live in `tests/ontology/`:

- `test_ontology_overall.py` — module-level behavior
- `test_ontology_annotations.py` — annotation parsing/validation
- `test_ontology_public_api.py` — public export surface
- `test_ontology_composability.py` — composability helpers, vocabulary dedup invariant, MCP real-vocabulary behavior
- `test_ontology_bridge.py` — pinned vocabulary bridge: copy/pin verification (SHA-256, schema, embedded digests, counts), declared-label resolution rules, identifier-free output, gate-script behavior

Run: `uv run --extra dev python -m pytest tests/ontology/ -v`

## Dependencies

Standard library only (`json`, `pathlib`, `re`, `collections`). No external NLP dependencies.

## Troubleshooting
- **Validation fails for valid terms**: check that `src/gnn/ontology/act_inf_ontology_terms.json` exists, is valid JSON, and includes the terms; term matching is case-insensitive (case-folded), so `hiddenstate` and `HiddenState` are equivalent.
- **No reports produced**: run step 3 first so GNN files are parsed, and pass `verbose=True` for per-file logs.
- **`ontology_id` is `null`**: the matched label has no counterpart in ontology release v5 (declared metadata is not an identifier); run `just ontology-pin` to confirm the pinned copy still matches its pin.

## Summary

The Ontology module validates GNN `ActInfOntologyAnnotation` sections against the Active Inference ontology term set and reports per-model compliance. Downstream steps consume these reports for render, LLM, and analysis work.

## License and Citation

This module is part of the GeneralizedNotationNotation project. See the main repository for license and citation information.

## References

- Project overview: ../../../README.md
- Comprehensive docs: ../../../DOCS.md
- Architecture guide: ../../../ARCHITECTURE.md
- Pipeline details: ../../../docs/pipeline/README.md

---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
- **[SKILL](SKILL.md)**: Capability API
