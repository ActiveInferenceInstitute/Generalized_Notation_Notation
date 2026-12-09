# Validation Tests

Pytest coverage for `src/gnn/validation/`.

This folder contains module-focused tests for semantic validation and consistency checks.

## Test Files

- `test_consistency_contract.py` — canonical consistency behavior and best-effort receipts.
- `test_consistency_brace_text.py` — core-053: text in the retired `StateSpaceBlock { ... }` syntax is checked like any text without GNN sections.
- `test_reliability_validation.py` — current-run validation verdicts and replay-safe receipts.
- `test_performance_profiler_markdown.py` — core-054: the performance profiler reads variables and connections from canonical GNN markdown.
- `test_validation_overall.py` — module-level aggregate contract for the validation folder.
- `test_validation_public_api.py` — public API surface: `get_module_info`, `FEATURES`, `__version__`, `SemanticValidator`/`ConsistencyChecker`/`PerformanceProfiler` edge cases, and `process_validation`.
- `test_workflow_contracts.py` — the step-6 orchestrator contract (template kwargs, stage receipts, accumulation across passes, score averaging), the uniform best-effort error contract, cycle detection, and shared structure helpers.
- `test_core021_retired_validation.py` — core-021: the retired brace-syntax semantic rules stay gone, and `validation.simple`, `type_checker.analysis_utils` and `type_checker.estimation_strategies` warn on import (checked in fresh interpreters).

Run:

```bash
uv run --extra dev python -m pytest tests/validation/ -q
```
