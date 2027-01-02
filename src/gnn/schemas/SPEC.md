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
| `render_processing_summary.schema.json` | JSON Schema 2020-12 for `gnn.render_processing_summary/v1` |

Two standard-library Python leaves live beside the schema files:
`section_contract.py` (the section universe and required/optional
classification) and `extension_registry.py` (registered extension sections and
the private `X-<Owner>-<Name>` naming rule, schema `gnn-extension-sections/v1`).

Runtime parsing and validation use **`src/gnn/parsers/schema_parser.py`**, **`schema_serializer.py`**, and related code in **`src/gnn/parsers/`**.

Two standard-library Python modules hold notation contracts:

- `section_contract.py` — the canonical section inventory and the required
  sections at two levels: `PARSE_REQUIRED_SECTIONS` (five sections,
  `GNN-E001` in `gnn validate` and the language servers) and
  `COMPLIANCE_REQUIRED_SECTIONS` (= `REQUIRED_SECTIONS`, nine sections, the
  formal schemas and the compliance gate). The parse level is a subset of the
  compliance level. `SectionLevel`, `required_sections(level)`,
  `section_headings(content)`, `missing_required_sections(content, level)` and
  `check_section_compliance(content)` (a `SectionCompliance` with `missing`,
  `compliant` and `to_dict()`) are the shared helpers.
- `matrix_literal.py` — `parse_matrix_literal(text, declared_shape=None)`, the
  one reader for numeric matrix literals. Parentheses, brackets and inner
  braces delimit lists; outer braces delimit the value, so `{(a, b)}` is a
  vector and `{(a, b),}` a 1xN matrix; `#` comments end at the line. With a
  declared shape, leading singleton axes are added or removed so a declared
  vector stays a vector and a declared 1xN matrix stays a matrix; values are
  never reordered. Non-numeric entries raise `MatrixLiteralError` (a
  `ValueError`). Evaluation uses `safe_literal_eval` with `MATRIX_MAX_LEN`.
  `declared_shape_agrees(shape, declared)` accepts the declared shape, its
  form without trailing singleton axes (`[3,1]` accepts `[3]`), a scalar for
  an all-ones declaration, and the action-major layout of a rank-three
  declaration.

## Requirements

- **Python** >= 3.12 (see repo `pyproject.toml`).
