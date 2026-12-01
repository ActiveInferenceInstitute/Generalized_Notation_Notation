# `gnn/utils/pipeline_orchestration/` — README

Concern-package home (S2-33 split). The old `gnn/utils/<module>.py` paths were
removed with the SC-38 facade takedown — import from this package. Layout, invariants
(frozen `_EXPORT_MAP` values, lazy loading), and gating tests are listed in
[`AGENTS.md`](AGENTS.md).

`pipeline_step_dependencies`, `pipeline_template` and `pipeline_validator` are
earlier import paths of `gnn.pipeline.step_dependencies`,
`gnn.pipeline.step_script` and `gnn.pipeline.step_prerequisites`; import the
`gnn.pipeline` modules in new code.
