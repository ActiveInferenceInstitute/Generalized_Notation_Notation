# Parsers Tests Agent

## Overview
This directory owns pytest coverage for `src/gnn/parsers/`.

## Purpose
- Validate the public parsing surface: frontmatter helpers, markdown parsing,
  the parse-tree outline, and the format registries.
- Keep tests aligned with `src/gnn/parsers/AGENTS.md` and `README.md`.
- Do not place production implementation logic here.

## Verification
Run `uv run --extra dev python -m pytest tests/parsers/ -q`.

`test_parsers_public_api.py` exercises `has_frontmatter`, `parse_frontmatter`,
`MarkdownGNNParser.parse_string` (including empty-content error reporting) and
`get_parse_tree_visualization` on small deterministic GNN inputs.

`test_markdown_serializer_literals.py` checks that a trailing-comma braced
matrix (`{(a,b),}`, a 1xN matrix) survives Markdown parse → serialize →
extract, while a declared vector is written as `{a,b}` without a comma.

`test_parsers_registry.py` checks `PARSER_REGISTRY` / `SERIALIZER_REGISTRY`
entries and `GNNParsingSystem` format listing plus string parsing.

`test_markdown_section_headings.py` covers section-heading spelling: the spaced
`## ActInf Ontology Annotation` spelling reaches the ontology parser with a
visible warning, an unrecognized `ActInf…` heading warns instead of leaving
silently empty bindings, canonical headings stay warning-free, and whitespace
normalization applies to the other canonical sections too.

`test_serializer_comment_safety.py` serializes a model with a multi-line
annotation through every registered serializer, strips each target language's
comments, strings and documentation elements with a small lexer, and asserts
that no annotation line remains in code; data formats must hold the annotation
as one value.

`test_serializer_determinism.py` serializes two parses of one source, whose
parse clocks differ, through every registered serializer and requires identical
bytes; it also covers source-supplied timestamps, `include_timestamps` and
`SOURCE_DATE_EPOCH`.

`test_serializer_identifiers.py` round-trips names such as `π`, `s'`, `in` and
`TypeOK` through every registered serializer, and checks the declared native
identifiers of TLA+, Coq, Alloy, Z, Scala, Haskell, Agda, Isabelle, Maxima and
XSD against each language's identifier syntax and keywords, written out
independently of the implementation, and against `MODEL_DATA`'s
`identifier_map`.

`test_formal_serializer_shapes.py` checks that TLA+, Coq, Alloy and Z declare
vectors, matrices and symbolic sizes by their declared shape, keep GNN's `[1]`
scalar a scalar, and read the shapes back. `test_variable_constraints_roundtrip.py`
checks that symbolic sizes (`dimension_references`) survive every reader.
