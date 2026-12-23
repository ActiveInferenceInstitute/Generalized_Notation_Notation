# `gnn/utils/runtime_safety/` — agent contract

Concern-package home (S2-33 split; design: `docs/development/utils_split_design.md`).
The old top-level module paths under `gnn/utils/` were removed with the
SC-38 facade takedown — import from this package.

## Invariants

- `_EXPORT_MAP` keys in `gnn/utils/__init__.py` are frozen (113 keys,
  golden-asserted by `tests/tests/test_infrastructure_exports.py`); this
  package's leaf modules are the *values*.
- No import-time side effects at package level: leaves load on first use
  (`tests/tests/test_light_import.py` is the gate).
- Cross-family imports go through leaf modules, never through any facade.
- Zero behavior changes: this package is a mechanical reorganization; the
  per-module contracts live in each leaf's docstring.

## Shared run leaves

`cancellation.py` (`CancelToken`) and `julia_probe.py` (`julia_executable`,
the headless `julia_subprocess_env` and the committed-project lookup)
import only the standard library. `gnn.pipeline`, `gnn.setup`,
`gnn.security` and `framework_availability.py` sit below `gnn.execute` and
take these names from here, as does the `gnn.api` transport;
`gnn.execute.subprocess_envelope`, `gnn.execute.julia_setup` and
`gnn.execute.julia_env` re-export the same objects. Keep both files free of
`gnn` imports
(`tests/architecture/test_dependency_direction.py`).

`matrix_file.py` reads `@file("...npy", sha256="...")` values of
`InitialParameterization`, writes tables beside rendered scripts and restores
them there. It imports only the standard library at module level; NumPy loads
inside the functions. `run_context.py` uses it to stage each model's tables with
the model, and callers compare shapes with the declaration.

`worker_admission.py` (`validate_worker_count`) is the bounded worker-limit
admission used by `gnn.utils.arguments` and `gnn.utils.config_io`; it imports
only the standard library and `gnn.pipeline.admission` re-exports the same
function, so `gnn.utils` never imports `gnn.pipeline` to admit a worker count.

`atomic_files.py` (`atomic_write_text`, `atomic_write_bytes`) is the single
atomic-write recipe and `run_context.py` (`RunContext`, `ModelRef`,
`current_run_context`) is the invocation snapshot and its accessor. They import
only the standard library and this package; `gnn.pipeline._io` and
`gnn.pipeline.run_context` re-export the same objects, so the streaming worker
supervisor and the framework probes honour the invocation deadline without
importing `gnn.pipeline`. Tests that replace the accessor for those consumers patch
`gnn.utils.runtime_safety.run_context.current_run_context`.

`subprocess_envelope.py` (`run_subprocess_envelope`, its sentinel exit codes),
`sandbox.py` (the `GNN_SANDBOX` policy) and `script_deadline.py` (the
synchronous script-deadline scope variable) are the execution primitives that
`framework_availability.py` probes through. They import only the standard
library, psutil (optional) and this package; `gnn.execute.subprocess_envelope`,
`gnn.execute.sandbox` and `gnn.execute.preconditions` re-export the same
objects, and the envelope and sandbox loggers keep their `gnn.execute.*` names.

`workspace_paths.py` owns the workspace path policy for the HTTP API and the
MCP tools of `gnn.execute`, `gnn.setup` and `gnn.llm`. It imports only this
package's `filesystem` leaf; `gnn.api.path_utils` re-exports it.

## Tests

`tests/tests/test_infrastructure_exports.py` (frozen surface),
`tests/tests/test_light_import.py` (lazy facade), and the per-family suites
under `tests/`.
