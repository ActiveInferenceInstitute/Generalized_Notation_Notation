# Parsers — specification

## Role

`src/gnn/parsers/` implements multi-format **parse** and **serialize** for GNN models: one pair of modules per family of formats, plus shared infrastructure.

## Registries

- **`system.py`** — `PARSER_REGISTRY` (23 entries), `SERIALIZER_REGISTRY` (22 entries), class **`GNNParsingSystem`**. PNML has a parser but no serializer registry entry; see **[../SPEC.md](../SPEC.md)**.
- **`common.py`** — **`GNNFormat`** enum, **`GNNParser`** protocol, internal representation types, shared helpers.

## Layout

| Pattern | Purpose |
|---------|---------|
| `*_parser.py` | Format-specific parsing |
| `*_serializer.py` | Format-specific output |
| `grammar_parser.py` / `grammar_serializer.py` | BNF / EBNF |
| `schema_parser.py` / `schema_serializer.py` | XSD, ASN.1, PKL, Alloy, Z (parsers vary) |
| `xml_parser.py` / `xml_serializer.py` | XML and PNML parsing |
| `unified_parser.py` | Optional unified entry |
| `validators.py` | Parser-oriented validation helpers |

## Serializer output roles

| Role | Formats | What the native text is |
|------|---------|-------------------------|
| Native source | Markdown | The GNN source language itself. |
| Data interchange | JSON, YAML, XML, Pickle | The model's fields as data; readers do not need `MODEL_DATA`. |
| Typed carrier | Lean | The FEP_Formal bridge's typed `FEP.GnnDocument` surface, plus `MODEL_DATA`. |
| Round-trip carrier, formal | TLA+, Coq, Alloy, Z | Declarations typed by each variable's declared shape (functions over index ranges; symbolic sizes as constants). No initial state, transition relation, parameter values or dynamics: nothing to model-check or prove. The model travels in `MODEL_DATA`. |
| Round-trip carrier, other | Isabelle, Agda, Scala, Haskell, Python, Maxima, Protobuf, PKL, XSD, ASN.1, BNF, EBNF | Element-type or schematic declarations and documentation; the model travels in `MODEL_DATA`. |

Carrier outputs are syntactically valid target-language files that read back
into GNN; they are not checkable semantic specifications. Semantic encodings
(finite domains, `Init`, `Next`, likelihood and transition values) belong to a
downstream exporter that validates its output with the target tool; the
carriers do not attempt them.

## Requirements

- **Python** >= 3.12 (project `requires-python`; see repo root `pyproject.toml`).
- Optional extras (e.g. protobuf) may be required for some formats at runtime.
- Installed PyYAML reads leading comments normally and reports malformed or
  unsupported-tag input as a failed parse. Loader failure cannot become apparent
  success through simplified recovery; the existing dependency-absent recovery
  implementation remains in use.
  Canonical JSON/YAML `time_specification.step_size` remains the supplied value
  on saved-file reopen, without timestep inference or coercion.
- Authored PKL class properties are parsed through complete line boundaries:
  the full declared type and optional default value remain distinct, including
  scalar and generic types. Type capture must not stop at its first character.
- XML discovery may find one physical element through multiple container and
  generic XPath paths. Each element contributes once, in discovery priority;
  separate authored declarations remain separate even when their names match.
- ASN.1 and Z native `MODEL_DATA` line comments admit a JSON object from that
  line only. Later declarations cannot extend its payload or replace its model
  identity; present malformed/non-object data fails with a causal diagnostic.
  Absent metadata retains native declaration parsing, and existing ASN.1 block
  comment payloads remain supported.
- Alloy and Z saved-payload reconstruction preserves a supplied parameter
  description without adding an interpretation or changing its value.
- Markdown binds a trailing bracket `type=` field after trimming comma-field
  whitespace. `int` and `bool` reuse the existing INTEGER and BINARY types;
  `binary`, default float and unknown-type categorical recovery remain supported.
  Adjacent annotation fields remain in source `raw_sections`, without inferring
  initialized values or adding scientific datatype semantics.
- Every serializer that embeds `MODEL_DATA` builds it with
  `BaseGNNSerializer._create_embedded_model_data` (the Lean payload adds the
  same `extensions` and `checksum` keys to its canonical keys), and every
  format reader restores `extensions` and `checksum` through
  `BaseGNNParser._restore_embedded_extensions`. GNNSection, flags, Footer,
  Signature and custom sections therefore survive a round trip through every
  registered format (`tests/parsers/test_format_extension_sections.py`).
  Readers also restore each variable's `constraints`, which hold symbolic
  axis sizes (`dimension_references`); Lean's bridge payload does not carry
  them (`tests/parsers/test_variable_constraints_roundtrip.py`).
- Authored prose stays inside native comments. Line-comment emitters write
  every annotation line with the comment prefix (`base_serializer.comment_lines`);
  block comments and documentation elements break their own delimiters
  (`block_comment_text`, Coq also doubles quotes, Isabelle breaks cartouche
  delimiters, XSD escapes markup); string literals escape line breaks (PKL
  `pkl_string`). Embedded `MODEL_DATA` uses `comment_safe_json`, which writes
  `/*`, `*/`, `(*`, `*)`, `{-`, `-}` and `--` inside JSON strings as `\u`
  escapes (and, in Coq and Isabelle comments, quotes as `\u0022`); the decoded
  value is unchanged. `tests/parsers/test_serializer_comment_safety.py` lexes
  every registered serializer's output with a multi-line annotation.
- Native identifiers come from `identifiers.identifier_map` with the target
  language's `IDENTIFIER_RULES` entry: valid unreserved names are kept, other
  names are transliterated (`π` -> `pi`, `'` -> `_prime`), reserved words are
  suffixed with `_` and collisions are numbered in sorted-name order.
  `MODEL_DATA` records changed spellings under `identifier_map`
  (emitted -> GNN name) and readers restore them
  (`tests/parsers/test_serializer_identifiers.py`).
- Serializations are deterministic: the same model gives the same bytes in
  every registered format. Readers record source-supplied `created_at` /
  `modified_at` in `GNNInternalRepresentation.authored_timestamps`, and those
  are always written. Parse-clock stamps and generation times need
  `include_timestamps=True` (`BaseGNNSerializer`, `GNNParsingSystem`);
  `SOURCE_DATE_EPOCH` replaces them when set
  (`tests/parsers/test_serializer_determinism.py`).
- Markdown reads numeric braced literals with
  `gnn.schemas.matrix_literal.parse_matrix_literal`, the reader `gnn.extract`
  and the `gnn.schema` dimension check also use. `{(a, b)}` and `{[a, b]}` are
  vectors, `{(a, b),}` and `{[a, b],}` are 1xN, `{[[a, b], [c, d]]}`,
  `{((a, b), (c, d))}` and `{(a, b), (c, d)}` are 2x2. An
  `InitialParameterization` literal is read against its `StateSpaceBlock`
  declaration: leading singleton axes are added or removed so a declared
  vector (`D[2]`, column vector `D[2,1]`) is a vector and a declared 1xN
  matrix (`C[1,2]`) is a matrix (`tests/gnn/test_matrix_literal.py`).
  Non-numeric braced rows keep the row reader; a row it cannot parse keeps
  the whole value as text and no row is dropped silently
  (`tests/parsers/test_markdown_bracket_literals.py`).
- Markdown records a braced matrix literal that ends with a comma
  (`A={(0.5,0.5),}`) as `metadata["markdown_trailing_comma"]`, and the Markdown
  serializer writes the comma back. A vector value is written as `{a,b}`,
  which every reader also reads as a vector.
- Nested JSON lists with lowercase booleans reuse the public bounded literal
  parser's length/depth guards before JSON decoding. Scalar values, quoted text
  and shape are preserved; JSON mappings are not newly admitted. Rejected,
  malformed and overlimit arrays retain their existing recovery behavior.
- Native Agda function and constructor headers start at a complete source-line
  token. A following function body must repeat the whole declared name;
  adjacent `data` declarations cannot be consumed as a suffix-name body.
  Blank lines and constructor indentation preserve the same declaration values.
  This extraction does not compile Agda or certify its proofs. Untyped TLA+
  variable roles remain name-based heuristics, rather than declared scientific
  types or a theorem-prover result.

## Testing

Primary coverage lives under `tests/test_gnn*.py` and `src/gnn/testing/`. Run e.g. `uv run --extra dev python -m pytest tests/gnn/test_gnn_parsing.py -q`.
