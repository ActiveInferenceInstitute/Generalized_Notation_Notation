# Working on `gnn.parsers.schema_formats`

This subpackage belongs to the reader core (`CORE_PACKAGES` in
`tests/architecture/core_layers.py`).

## Guidelines

- Keep every parser limited to standard library, `defusedxml`, and sibling
  `gnn.parsers` modules — never import NumPy or runtime packages here.
- Preserve exact re-exports through `src/gnn/parsers/schema_parser.py` so
  existing callers and `unified_parser.py` receive the same class objects.
- Run `pytest tests/parsers/ tests/architecture/` after changing any parser.
