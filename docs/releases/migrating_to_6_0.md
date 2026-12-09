# Migrating from GNN 5.4.1 to 6.0

GNN 6.0 changes two defaults for generated files and the shape of single-group parameter values. Update any consumer that constructs a pickle export path, requires timestamps in serialized data, or compares parsed parameter shapes.

## Read the recorded pickle export path

The `pickle` format name stays the same. Automatic exports now use `.pickle` for Python binary pickle. The directory writer produces `<stem>.pickle`, and Step 7 produces `<model>_pickle.pickle` in each model's directory. Step 7 records the exact path in `export_results.json`, under `files_exported[].exports.pickle.export_file`. Consume that path when the manifest is available. For scripts with a fixed path, update the suffix to `.pickle`.

If a downstream interface requires a binary Python pickle at a specific `.pkl` path, supply that path directly to the compatibility writer. The function returns `(ok, message)`.

```python
from gnn.export.format_exporters import export_to_python_pickle

ok, message = export_to_python_pickle(model_data, "exports/model.pkl")
if not ok:
    raise RuntimeError(message)
```

The parser and export validator still accept binary `.pkl` produced by earlier GNN releases. Apple PKL text uses `.pkl` and remains a separate format. Keep archived manifests and their files together. [Export integration](../gnn/integration/gnn_export.md)

## Request generated timestamps when needed

JSON, YAML, XML and binary pickle now omit parser-generated `created_at` and `modified_at` by default. Python and Apple PKL source serializers also omit their generated-time header. Source timestamp fields recorded by the reader are retained in their supported formats. Consumers that treated the generated fields as mandatory can accept absent fields or opt into timestamps at serialization.

```python
from gnn.parsers import GNNFormat, GNNParsingSystem

system = GNNParsingSystem(include_timestamps=True)
result = system.parse_file("model.gnn.md")
if not result.success or result.model is None:
    raise ValueError("Could not parse model.gnn.md")
serialized = system.serialize(result.model, GNNFormat.JSON)
```

Set `SOURCE_DATE_EPOCH` to a valid integer Unix timestamp when opting in and a fixed generation time is required. The setting controls generated values and preserves timestamps from the source document. A malformed `SOURCE_DATE_EPOCH` is rejected when timestamp generation uses it. [Serialization settings](../../src/gnn/parsers/README.md#reproducible-output)

## Expect 1-D values from single-group parameter blocks

An `InitialParameterization` value written as one brace group with one tuple now parses as a 1-D value. GNN 5.4.1 wrapped it in an extra outer list. Blocks with more than one tuple keep their shape.

| Source line | 5.4.1 value | 6.0 value |
|---|---|---|
| `E1={(0.5, 0.5)}` | `[[0.5, 0.5]]` | `[0.5, 0.5]` |
| `lam={(0.0)}` | `[[0.0]]` | `[0.0]` |
| `M={(0.9, 0.1), (0.2, 0.8)}` | `[[0.9, 0.1], [0.2, 0.8]]` | `[[0.9, 0.1], [0.2, 0.8]]` |

Braces that hold exactly one bracketed literal only delimit it. A `StateSpaceBlock` declaration settles the shape when it names one: a variable declared `R[1,2]` with `R={(0.3, 0.7)}` stays 1x2, and a declared vector stays a vector. For an undeclared value, a trailing comma keeps the outer axis: `U={(0.1, 0.9),}` reads as `[[0.1, 0.9]]`. The [matrix literal reader](../../src/gnn/schemas/matrix_literal.py) documents the grammar.

Consumers that compare a parsed shape with a stored one (for example `(1, n)` digests or round-trip tests) should expect `(n,)` for these values. A consumer that must read files from both releases can drop a leading axis of size 1 before comparing.

## Existing validator and writer entry points

`GNNTypeChecker.validate_gnn_files` continues to return the literal values `True`, `2`, or `False`. New code can use `validate_gnn_files_outcome` for the typed result and its exit code. `GNNValidator(enable_round_trip_testing=True)` still supplies its default tester. The compatibility graph writers retain source node identifiers and, with NetworkX available, typed node and edge attributes. The compatibility XML writer keeps its recursive model dictionary. The Step 7 registry exposes its own structured graph and XML projections. [Changelog](../../CHANGELOG.md)

## Locate the manuscript custody receipt

Raw-path readers should use the [manuscript custody receipt](receipts/manuscript_render_manifest.json) at `docs/releases/receipts/manuscript_render_manifest.json` for GNN 6.0. Published earlier revisions retain their receipt at `output/data/manuscript_render_manifest.json`. The `load_render_manifest(project_root)` reader supports both checkout layouts, and fresh recordings use the current path.

The GNN receipt binds Template's completed validation inventory. Keeping it outside the inventoried output tree lets both records verify against the final checkout.
