# Schemas — specification

## Role

Schema **source files** for validating or describing serialized GNN models:

| File | Format |
|------|--------|
| `json.json` | JSON Schema |
| `yaml.yaml` | YAML-oriented schema / guidance |
| `proto.proto` | Protocol Buffers |
| `xsd.xsd` | XML Schema |
| `asn1.asn1` | ASN.1 |
| `pkl.pkl` | Pkl |
| `run_summary_identity.schema.json` | JSON Schema 2020-12: run execution summary identity |
| `run_manifest_index.schema.json` | JSON Schema 2020-12: run manifest index 3.2 |
| `run_replay.schema.json` | JSON Schema 2020-12: `gnn.run_replay/v1` receipt |

Two standard-library Python leaves live beside the schema files:
`section_contract.py` (the section universe and required/optional
classification) and `extension_registry.py` (registered extension sections and
the private `X-<Owner>-<Name>` naming rule, schema `gnn-extension-sections/v1`).

Runtime parsing and validation use **`src/gnn/parsers/schema_parser.py`**, **`schema_serializer.py`**, and related code in **`src/gnn/parsers/`**.

## Requirements

- **Python** >= 3.12 (see repo `pyproject.toml`).
