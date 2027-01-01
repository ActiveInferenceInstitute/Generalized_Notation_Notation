# Schema Formats (`gnn.parsers.schema_formats`)

Format-specific formal schema parsers extracted from `gnn.parsers.schema_parser`.

## Modules

- `common.py` — shared `MODEL_DATA` line-comment extraction and `TimeSpecification` helpers.
- `xsd.py` — XML Schema Definition (`XSDParser`) using `defusedxml`.
- `asn1.py` — ASN.1 schema parser (`ASN1Parser`).
- `pkl.py` — Apple Pkl parser (`PKLParser`).
- `alloy.py` — Alloy specification parser (`AlloyParser`).
- `z_notation.py` — Z Notation parser (`ZNotationParser`).

## Compatibility

Public imports remain available from `gnn.parsers.schema_parser`, which re-exports
the exact classes and helpers defined here.
