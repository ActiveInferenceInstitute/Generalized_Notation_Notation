# gnn.types — Shared GNN Dataclass Types

## Overview

**Purpose:** Single authoritative home for the shared dataclass types used
across the GNN pipeline (parsing, validation, rendering, round-trip testing),
kept dependency-light so any consumer can import it without dragging
pipeline weight.

**Pipeline step:** Cross-cutting (consumed by steps 3, 5, 6, 7, 11 and the
schema validator).

**Category:** Core types.

**Status:** Maintained.

**Version:** 1.0.0

## Core Functionality

1. `ValidationLevel` — enum of validation depths (BASIC, STANDARD, STRICT,
   RESEARCH, ROUND_TRIP).
2. `GNNSyntaxError` — syntax error with line/column and `format_message()`.
3. `ValidationResult` — round-trip aggregation with success-rate helpers.
4. `GNNVariable`, `GNNConnection`, `ParsedGNN` — the parsed-document model.
5. `ParseResult` — parse outcome wrapper (model, errors, warnings).
6. `RoundTripResult` — per-format pair round-trip outcome.
7. `ComprehensiveTestReport` — format-matrix keyed test report.
8. `GNNFormat`, `GNNInternalRepresentation` — re-exported from
   `gnn.types.syntax` along with `ParseResult`.

## Module Structure

- `__init__.py` — public re-export surface (`__all__`), with lazy aliases for
  the syntax classes. The shared types load independently of the parsers.
- `definitions.py` — the dataclass definitions and the lazy `ParseResult`
  re-export. Syntax types used in annotations are quoted.
- `syntax.py` owns format and connection enums, the syntax tree, visitor
  contract, internal representation and parse result. Keep the existing
  pickle globals in sync with the re-exports in `gnn.parsers.common`.

## Dependencies

- The shared dataclasses use the standard library (`dataclasses`, `datetime`,
  `enum`, `typing`).
- Importing any syntax type must leave parser and validator modules unloaded.

## Testing

```bash
uv run --extra dev python -m pytest tests/gnn/ -q
```
