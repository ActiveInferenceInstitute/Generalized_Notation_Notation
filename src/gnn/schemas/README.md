# GNN Schema Definitions

Schema files defining the structural contracts for valid GNN models across multiple serialization formats.

## Included Schemas

| File | Format | Purpose |
|------|--------|---------|
| `json.json` | JSON Schema | Primary validation schema |
| `yaml.yaml` | YAML | YAML format validation |
| `xsd.xsd` | XML Schema | XML format validation |
| `proto.proto` | Protocol Buffers | Binary format definition |
| `asn1.asn1` | ASN.1 | Formal notation schema |
| `pkl.pkl` | PKL | Textual Apple PKL DSL serialization reference |
| `run_summary_identity.schema.json` | JSON Schema 2020-12 | Identity fields of a run's execution summary |
| `run_manifest_index.schema.json` | JSON Schema 2020-12 | Run manifest index, schema version 3.2 |
| [`model_record.schema.json`](model_record.schema.json) | JSON Schema 2020-12 | Readable `gnn-model-record/v1` output of `gnn.model_record.read_model` |
| `run_replay.schema.json` | JSON Schema 2020-12 | `gnn.run_replay/v1` replay receipt |
| `render_processing_summary.schema.json` | JSON Schema 2020-12 | [Step 11 render results](../render/README.md#verify-one-render) |

The run and render receipt schemas are loaded by
`gnn.pipeline.receipt_schemas.receipt_schema(name)`; see
[durable runs](../../../docs/development/durable-runs.md).

## Python leaves

| Module | Purpose |
|--------|---------|
| `section_contract.py` | Canonical section universe and required/optional classification |
| `extension_registry.py` | Registered extension sections, the private `X-<Owner>-<Name>` naming rule and `classify_section` |

Both import only the standard library. `extension_registry.registry_document()`
returns the registry as one `gnn-extension-sections/v1` document, which
`gnn capabilities --json` reports under `extension_sections`. See [extension sections](../../../docs/gnn/reference/gnn_syntax.md#extension-sections).

## Python contracts

- `section_contract.py` — canonical section inventory and the parse-level and
  compliance-level required sections.
- `matrix_literal.py` — `parse_matrix_literal`, the one reader for numeric
  matrix literals, read against the `StateSpaceBlock` declaration.

## Usage

Schemas are loaded by `gnn/schema_validator.py` during Steps 5–6 (type checking and validation).

## See Also

- [Parent: gnn/README.md](../README.md)
- [AGENTS.md](AGENTS.md) — Architecture documentation
