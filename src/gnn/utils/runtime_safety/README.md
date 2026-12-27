# `gnn/utils/runtime_safety/` — README

Concern-package home (S2-33 split). The old `gnn/utils/<module>.py` paths were
removed with the SC-38 facade takedown — import from this package. Layout, invariants
(frozen `_EXPORT_MAP` values, lazy loading), and gating tests are listed in
[`AGENTS.md`](AGENTS.md).

A call to `check_framework` without a per-call timeout reads
`GNN_FRAMEWORK_PROBE_TIMEOUT_SECONDS` (1 to 600 whole seconds, default
30). An explicit API timeout takes precedence. The script deadline,
invocation deadline and cancellation token continue to apply. Specialized
runners with explicit probe budgets keep their own settings.
