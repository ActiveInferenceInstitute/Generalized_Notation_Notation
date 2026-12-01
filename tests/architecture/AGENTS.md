# Architecture Tests

## Overview

Dependency-direction and import-surface contracts for the `gnn` package.

- **Scope**: whole-tree static import edges (AST, including function-scope,
  relative, `TYPE_CHECKING` and literal `importlib.import_module` imports) and
  fresh-subprocess `sys.modules` checks.
- **Source under test**: `src/gnn/api`, `src/gnn/cli`, `src/gnn/operations`,
  `src/gnn/pipeline`, `src/gnn/report`, `src/gnn/template`, and the reader core
  listed in `core_layers.py` (`CORE_PACKAGES`).
- **Core layering** (`test_core_layering.py`): core packages import only core
  packages, eagerly or lazily; the upward aliases (`UPWARD_ALIASES` in
  `core_layers.py`, with `ALIAS_EXPORTS` in the test for their lazily exported
  names) are pure re-exports; the strongly connected components (`KNOWN_SCCS`) and the
  reciprocal pairs (`KNOWN_RECIPROCAL_PAIRS`) only shrink. Alias edges are left
  out of both cycle measures.

## Rules

- Do not weaken a direction contract to admit a new edge; move the shared code
  below both packages (see `gnn.operations`) or keep a renderer with its
  producer and re-export it from the consumer.
- Import probes must run in a new `sys.executable` interpreter; the pytest
  process has already imported most of the tree.
- Keep the scanner self-checks: they prove the AST walk still finds relative,
  function-scope and dynamic imports.
- The frozen lists (`UPWARD_ALIASES`, `ALIAS_EXPORTS`, `KNOWN_SCCS`,
  `KNOWN_RECIPROCAL_PAIRS`) may only shrink. Never add an alias, a core-to-runtime
  edge or a cycle to make a test pass: move the shared code into a
  standard-library leaf below both layers, or inject it from the runtime side.
