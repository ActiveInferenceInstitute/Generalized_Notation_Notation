# gnn.schema — Lightweight GNN Document Schema and Validation

## Overview

A second, deliberately lightweight parsing/validation surface for GNN
documents, independent of the formal parser in `gnn.schema_validator`:
section checks, connection-edge extraction, state-space parsing, and
parameterization-vs-declaration shape cross-checks, plus a JSON Schema for
parsed model objects. Import-light by design (stdlib only at module scope)
so headless consumers (`lsp`, `cli` watcher, `extract`) can use it without
pulling pipeline weight.

## Components

- `parser.py` — implementation module:
  - `GNNParseError` (dataclass: `code`, `message`, optional `line`) and
    `GNNVariable` (name/type/dimensions/params), `GNNConnectionEdge`
    (src/tgt + optional annotations)
  - `REQUIRED_SECTIONS` and `validate_required_sections(content)` — the
    parse level of `gnn.schemas.section_contract` (`PARSE_REQUIRED_SECTIONS`,
    `GNN-E001` errors), reported in contract order (never set order, which
    varies with the hash seed)
  - `validate_compliance_sections(content)` — the sections the compliance
    level (`COMPLIANCE_REQUIRED_SECTIONS`) adds, as `GNN-W004` warnings
  - `GNN_MODEL_SCHEMA` — JSON Schema dict for a single parsed GNN model
  - `validate_gnn_object(obj)` — validate a dict against the schema
  - `parse_connections(content)` — extract edges with optional annotations
  - `parse_state_space(content)` — state-space block parsing
  - `validate_matrix_dimensions(...)` — cross-check parameterization vs
    dimension declarations (`parameter_dimensions.py`). Values are read with
    `gnn.schemas.matrix_literal.parse_matrix_literal` against the declaration
    and compared with `declared_shape_agrees`, the same reader and rule the
    Markdown parser, `gnn.extract` and the type checker use. A scalar satisfies
    an all-ones declaration (`t[1]` with `t=0`); non-numeric values are not
    shape-checked.
- `diagnostic_providers.py` — section diagnostic-provider hook:
  `register_diagnostic_provider(section, provider)`,
  `unregister_diagnostic_provider`, `registered_diagnostic_sections` and
  `run_diagnostic_providers(content, *, file_path)`. A provider is a callable
  taking a `SectionContext` and returning `GNNParseError` diagnostics; it runs
  for every `## <section>` heading whose stripped text equals the registered
  name, in document then registration order. Diagnostics without a line are
  placed on the heading; provider exceptions propagate. Section names are
  plain strings, so the hook needs no section-registry import.
- `__init__.py` — thin re-export surface (no logic)

## Invariants

- Import-light: module scope stays stdlib-only; heavier dependencies are
  never pulled in transitively through `gnn.schema`.
- Independent of `gnn.schema_validator`/`gnn.parsers`: no import in either
  direction (this is the lightweight surface; the formal parser lives
  elsewhere).
- All validators return structured results (`GNNParseError` lists) rather
  than raising on the first problem.

## Key Exports

```python
from gnn.schema import (
    GNN_MODEL_SCHEMA,
    REQUIRED_SECTIONS,
    GNNConnectionEdge,
    GNNParseError,
    GNNVariable,
    parse_connections,
    parse_state_space,
    validate_gnn_object,
    validate_matrix_dimensions,
    validate_required_sections,
)
```

## Consumers

- `gnn.lsp` (watcher/diagnostics), `gnn.cli`, `gnn.extract` — headless
  consumers importing the light surface
- Downstream tooling validating GNN documents without the full pipeline