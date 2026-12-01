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

Runtime parsing and validation use **`src/gnn/parsers/schema_parser.py`**, **`schema_serializer.py`**, and related code in **`src/gnn/parsers/`**.

Two standard-library Python modules hold notation contracts:

- `section_contract.py` — the canonical section inventory and the required
  sections.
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
