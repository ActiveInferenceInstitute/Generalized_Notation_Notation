# Parsers — agent notes

## Purpose

Multi-format I/O for GNN: **23** `GNNFormat` values, **23** parsers, **22** serializers in **`system.py`** (see **[../SPEC.md](../SPEC.md)**).

## Entry points

- **`GNNParsingSystem`** — the registry-driven system in **`system.py`**; instantiate and call `parse_file`, `serialize`, etc.
- **`gnn.parsers.basic`** — structural/formal parse surface (`GNNFormalParser`, `parse_gnn_formal`, `validate_gnn_syntax`, `GNNFormatSpec`). Its same-named `GNNParsingSystem` is not re-exported from the package; use `gnn.parsers.basic.GNNParsingSystem` explicitly.
- **`frontmatter.py`** — `parse_frontmatter` / `has_frontmatter`.
- **`PARSER_REGISTRY` / `SERIALIZER_REGISTRY`** — maps `GNNFormat` to concrete classes.
- **`common.py`** defines the `GNNParser` protocol and re-exports `GNNFormat`, syntax nodes and `ParseResult` from `gnn.types.syntax`.
- `validate_gnn_syntax` takes a keyword-only `validator_factory` for applications that supply a file validator. The package root constructs the standard validator on demand.

## Section headings

`MarkdownGNNParser` matches `## ` headings against its canonical section names.
A heading that differs only by whitespace — `## ActInf Ontology Annotation` for
`## ActInfOntologyAnnotation`, `## Model Name` for `## ModelName` — is
normalized to the canonical name, parsed under it, and reported through
`ParseResult.warnings` plus a `logger.warning`. A heading that names no section
but looks ontological (`ActInf…`, or any `…ontology…` spelling) also warns that
it produced no ontology bindings, so unrecognized spellings never leave
bindings silently empty. Raw heading text stays available in
`model.raw_sections`. The formal `schema_validator.GNNParser` remains
spelling-exact and reports the missing canonical section instead.

Readers that split markdown themselves — the visualization fallback parser,
the export metadata reader, the round-trip direct parser and the renderers —
key sections through **`common.canonical_section_heading`** (`GNN_SECTION_HEADINGS`),
so one heading names one section in every path.

## Adding a format

1. Extend **`GNNFormat`** in `common.py` if needed.
2. Implement parser (and serializer unless parse-only) classes. Embed round-trip data with
   `self._create_embedded_model_data(model)`, never a hand-built copy, and restore it with
   `_parse_from_embedded_data` or `_restore_embedded_extensions`; the parametrized
   `tests/parsers/test_format_extension_sections.py` covers every registered serializer.
   Write authored prose into comments with `comment_lines` / `block_comment_text`
   and embed `MODEL_DATA` with `comment_safe_json` (all in `base_serializer.py`);
   add the language's lexicon to `tests/parsers/test_serializer_comment_safety.py`.
   Emit native identifiers through `identifiers.identifier_map` with a rule in
   `IDENTIFIER_RULES`, and pass the map to `_create_embedded_model_data`.
3. Register in **`PARSER_REGISTRY`** and, if applicable, **`SERIALIZER_REGISTRY`** in **`system.py`**.
4. Add tests under `tests/` and extend `tests/testing/test_round_trip.py` (participation configured in `src/gnn/testing/round_trip_config.py`) if the format should participate in round-trip.

## Tests

```bash
uv run --extra dev python -m pytest tests/gnn/test_gnn_parsing.py tests/gnn/test_gnn_parsers_common.py \
  tests/parsers/test_markdown_serializer_literals.py \
  tests/parsers/test_format_extension_sections.py \
  tests/parsers/test_markdown_bracket_literals.py -q
```
