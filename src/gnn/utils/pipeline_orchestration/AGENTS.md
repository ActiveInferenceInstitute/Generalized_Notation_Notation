# `gnn/utils/pipeline_orchestration/` — agent contract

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
- `pipeline_step_dependencies`, `pipeline_template` and `pipeline_validator`
  are upward aliases: the step-registry-bound helpers live in
  `gnn.pipeline.step_dependencies`, `gnn.pipeline.step_script` and
  `gnn.pipeline.step_prerequisites`, and these modules only re-export them
  (`src/gnn/main.py`, an FEP custody contract file, and the frozen
  `gnn.utils` export surface still use the old paths). They are the frozen
  upward-alias allowlist in `tests/architecture/core_layers.py`: add no logic
  to them, never add another, and delete one once nothing needs its path. The
  package `__init__` resolves their names lazily, so importing this package or
  any core leaf never loads `gnn.pipeline`.

## Tests

`tests/tests/test_infrastructure_exports.py` (frozen surface),
`tests/tests/test_light_import.py` (lazy facade), and the per-family suites
under `tests/`.
