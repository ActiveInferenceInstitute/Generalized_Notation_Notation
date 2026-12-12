# GNN parsers

Multi-format **parse** and **serialize** for GNN models: one `*_parser.py` / `*_serializer.py` pair per format family, plus shared infrastructure.

## Entry points

- **`GNNParsingSystem`** in `system.py` — the registry-driven system: `parse_file`, `serialize`, format conversion.
- **`gnn.parsers.basic`** — the structural/formal parse surface (`GNNFormalParser`, `parse_gnn_formal`, `validate_gnn_syntax`, `GNNFormatSpec`); its own `GNNParsingSystem` is reachable only as `gnn.parsers.basic.GNNParsingSystem` to avoid colliding with the registry-driven one.
- **`frontmatter.py`** — `parse_frontmatter` / `has_frontmatter` for YAML frontmatter blocks.
- **`PARSER_REGISTRY`** / **`SERIALIZER_REGISTRY`** — map `GNNFormat` to concrete classes.
- **`GNNFormat`**, **`GNNParser`** (protocol) — `common.py`.

Canonical **enum size**, registry counts, and round-trip scope: **[../SPEC.md](../SPEC.md)**.

## Layout

See **[SPEC.md](SPEC.md)** for the full layout table (`grammar_*`, `schema_*`, `xml_*`, `unified_parser.py`, `validators.py`, etc.).

## Connection annotations

`Connection.annotation` preserves the label after a connection's colon without changing source or target names. JSON/YAML interchange and embedded model dictionaries serialize this optional field, and reconstruction restores it. Older dictionaries that omit it retain `None`. The focused regression `tests/gnn/test_connection_annotation_roundtrip.py` exercises absent and Unicode labels across every registered serializer/parser pair; this is label-fidelity evidence, not a claim of complete model fidelity for every format.

## Serializer output roles

| Role | Formats | What the native text is |
|------|---------|-------------------------|
| Native source | Markdown | The GNN source language itself. |
| Data interchange | JSON, YAML, XML, Pickle | The model's fields as data; readers do not need `MODEL_DATA`. |
| Typed carrier | Lean | The FEP_Formal bridge's typed `FEP.GnnDocument` surface, plus `MODEL_DATA`. |
| Round-trip carrier, formal | TLA+, Coq, Alloy, Z, Isabelle, Agda, Scala, Haskell, Maxima | Shape-aware declarations or descriptors. The model travels in `MODEL_DATA`. |
| Round-trip carrier, other | Python, Protobuf, PKL, XSD, ASN.1, BNF, EBNF | Element-type or schematic declarations and documentation; the model travels in `MODEL_DATA`. |

The TLA+, Coq, Alloy and Z outputs are **round-trip carriers, not checkable
specifications**. They declare each variable by its declared shape:
`A \in [(1..3) \X (1..2) -> Real]` in TLA+, `Parameter A : Fin.t 3 -> Fin.t 2
-> R.` in Coq, a `one sig` whose `value` relation has one `Int` column per axis
and a fact bounding the indices in Alloy, and `A: (1 .. 3) × (1 .. 2) → ℝ` in
Z. A symbolic size (`s[n_states]`) becomes a TLA+ `CONSTANT`, a Coq
`Parameter n_states : nat`, an Alloy `one sig` holding an `Int`, or a Z schema
component with the array's `dom` stated in the predicate part. GNN's `[1]`
scalar stays a scalar. None of them states an initial condition, a transition
relation, tensor values or dynamics; a model checker or proof assistant has
nothing to check. Semantic encodings are left to a downstream exporter with
tool-in-the-loop validation.

### Reading a declared shape

For a floating-point matrix with three rows and two columns the following
declarations keep the row index first.

| Carrier | Shape information visible without decoding the embedded model |
| --- | --- |
| Isabelle | Partial map on pairs of natural numbers with an explicit rectangular domain predicate. |
| Agda | A finite index of size 3 selects a function on a finite index of size 2. The real type is abstract. |
| Scala | Curried indices of types `Fin[3]` and `Fin[2]` with a `Double` result. |
| Haskell | `Finite 3 -> Finite 2 -> Double` inside the variable's data constructor. |
| Maxima | The symbolic descriptor `matrix_shape("float", [3, 2])`. Parameter documentation cannot overwrite that descriptor. |

These declarations document axes. The embedded `MODEL_DATA` retains
constraints, parameter values and edges. Scala and Haskell show edge
signatures in comments. There is no inferred implementation of an edge.
The [formal serializer tests](../../../tests/parsers/test_formal_serializer_shapes.py)
check each emitted declaration and each recovered model separately. An
extensionless file is recognized from its generated preamble, before a
long annotation can obscure the declaration. Execution in a native
toolchain is a separate validation task.

## Comments in serialized output

In Markdown, write `\## StateSpaceBlock` inside `ModelAnnotation` for a
literal line reading `## StateSpaceBlock`. A bare section heading still
starts a section. After indentation, the writer inserts one backslash
before a run of backslashes followed by `##`. The semantic reader removes
one backslash after splitting sections. To preserve a literal backslash
before those hashes in a hand-authored file, double the first backslash.
Ordinary backslashes are unaffected. Outer whitespace follows the existing
normalization rules and `---` on its own line remains a model separator.


A multi-line annotation stays documentation in every format. Line comments
carry their prefix on every line, block comments and documentation elements
cannot be closed by text inside them, and the embedded `MODEL_DATA` JSON escapes
comment delimiters inside its strings without changing the decoded value. The
comment text is documentation only; readers restore the annotation from
`MODEL_DATA`.

## Identifiers in native code

GNN names may contain `π` and other Unicode letters, digits, `_` and the prime
`'`; target languages are stricter and reserve words such as `in`, `type`,
`data` or `sig`. `identifiers.py` holds one identifier rule per target
language (TLA+, Coq, Alloy, Z, Scala, Haskell, Agda, Isabelle, Maxima, XSD
element names and Protobuf packages) and `identifier_map`, which maps a model's
names to valid, unreserved and distinct identifiers: valid names keep their
spelling, `π` becomes `pi`, the prime becomes `_prime` where it is not allowed,
Haskell type names are capitalized, reserved words get a `_` suffix and taken
spellings are numbered (`pi_2`). The result depends only on the set of names.
Module, theory and package names derived from the model name follow the same
rules.

`MODEL_DATA` keeps the GNN names and records each changed spelling under
`identifier_map` (emitted identifier -> GNN name), so a model-checker trace or
proof state naming `pi` can be mapped back to `π`. Every reader applies the map
with `restore_identifiers`, so a model read back carries the GNN names.

## Reproducible output

Serializing the same model gives the same bytes in every registered format.
Timestamps a reader took from the source document (JSON, YAML and pickle
`created_at` / `modified_at`, recorded in `model.authored_timestamps`) are model
data and are always written. The parse clock and the PKL / Python `Generated:`
line are written only with `include_timestamps=True` on a serializer or
`GNNParsingSystem`; `SOURCE_DATE_EPOCH`, when set, then replaces them, and a
malformed value raises `ValueError`.

## Pickle inputs

Pickle inputs use `safe_pickle_load` and `safe_pickle_loads` in
`binary_parser.py`. Both inspect the same bytes they reconstruct, reject
extension opcodes that could bypass the global allowlist, and reject bytes
after the first record. Parsing, schema validation and export validation use
this shared boundary. It limits object reconstruction; it does not authenticate
artifacts or bound memory and CPU use.

## Saved schema interchange

Saved YAML configurations accept ordinary leading comments. With PyYAML
available, malformed YAML or unsupported tags produce a failed parse with the
loader's cause; the simplified recovery parser is used only when PyYAML is
unavailable. A failed public `convert_file` parse leaves an existing destination
untouched. JSON and YAML readers retain the supplied `time_specification.step_size`
emitted by their canonical serializers, alongside the existing horizon and
discretization fields; they do not infer a timestep value.

Use `GNNParsingSystem(strict_structured=True)` to check canonical JSON and
YAML documents before conversion. It rejects duplicate mapping keys, unknown
top-level fields, invalid declarations and non-finite values. Strict YAML
requires PyYAML. Callers select strict admission explicitly.

`gnn.parsers.model_semantics.semantic_projection` and `semantic_digest` expose
the additive `gnn-model-semantics/v1` projection. It retains typed model fields,
authored metadata and raw sections, ordered axes, and equation order. Generated
node IDs, parse locations and timestamps are outside the projection. Its
SHA-256 identifies the projection separately from the saved artifact bytes.

ASN.1 `-- MODEL_DATA:` and Z `% MODEL_DATA:` comments carry a JSON object on
one native comment line. Reading that payload stops at the line boundary, so
later native braces cannot replace the saved model identity. When the line
comment supplies the interchange payload, malformed or non-object data produces
a failed parse with a causal diagnostic; absent metadata continues through the
native declaration reader. ASN.1's existing block comment interchange and its
extraction priority remain supported.

### Parameter and time sections

The assignment `t=2` can be an initial value or a model option. Readers use
the saved `section` field to return each parameter to `InitialParameterization`
or `ModelParameters` when converting back to Markdown. They also recover
descriptions and matrix spelling hints, including a trailing comma that
distinguishes one row from a vector. An older interchange record without
`section` keeps `None`, so Markdown uses its existing initial-value default.

A `Time` section may also carry a clock variable such as `DiscreteTime=t`
and a symbolic step such as `StepSize=dt`. The embedded time record retains
these declarations as metadata so they survive conversion back to Markdown.

The Lean serializer includes these fields and symbolic dimension references in
the parser-facing part of its `MODEL_DATA` comment. The typed document and its
canonical schema keep their existing representation. The registry regression
checks the restored assignments and the returned Markdown headings. It makes
no claim of formal equivalence for arbitrary native schemas.

## Markdown datatype fields

Bracket declarations accept comma-separated fields with surrounding whitespace,
including `reported[2, 1, type=int]`. The Markdown registry binds the trailing
`type=` field independently of adjacent annotation fields. `int` becomes the
existing `integer` datatype and documented `bool` becomes `binary`; the existing
`binary` spelling remains supported. Absent types retain the float default and
unrecognized types retain the categorical recovery. Original annotation text,
including default hints, remains in `raw_sections`; parsing does not initialize
new values from a hint.

Nested JSON list values containing lowercase booleans retain their exact shape
and scalar values. This array recovery reuses the literal parser's existing
10,000-character and depth-10 guards before decoding the untouched JSON source.
It does not add JSON mapping admission or change tuple, malformed-value or
overlimit existing recovery.

## Adding a format

1. Extend **`GNNFormat`** in `common.py` if needed.
2. Implement parser and (unless parse-only) serializer classes.
3. Register in **`PARSER_REGISTRY`** and **`SERIALIZER_REGISTRY`** in **`system.py`**.
4. Add tests under `tests/` and extend `tests/testing/test_round_trip.py` (participation configured in `src/gnn/testing/round_trip_config.py`) if the format should join the default round-trip list.

## Tests

```bash
uv run --extra dev python -m pytest tests/gnn/test_gnn_parsing.py tests/gnn/test_gnn_parsers_common.py -q
```

Agent-oriented detail: **[AGENTS.md](AGENTS.md)**.

For extensionless inputs the detector normally samples 2,000 characters.
When it sees a generated Coq, Z or Maxima comment header it can inspect
up to 65,536 characters in total to find the first line outside comments.
Use an explicit format hint for ambiguous inputs, including Markdown with
a longer copied preamble.
