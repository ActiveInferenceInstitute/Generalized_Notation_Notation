# Type Checker — Technical Specification

**Version**: [pyproject.toml](../../../pyproject.toml) (canonical)

## Purpose

Step 5 — Static type analysis and resource estimation for parsed GNN models.

## Architecture

```
type_checker/
├── __init__.py              # Package exports (GNNTypeChecker, estimate_file_resources,
│                            #   extract_gnn_dimensions, validate_dimension_compatibility,
│                            #   summarize_type_check_results, ValidationSummary)
├── checking/                # Core validation subpackage
│   ├── core.py              # GNNTypeChecker orchestrator (validate_content/_file/_files)
│   ├── sections.py          # Section-scoped content extraction (shared w/ estimation)
│   ├── summary.py           # ValidationSummary TypedDict + summarize_type_check_results
│   ├── dimensions.py        # Shape analysis + B-orientation verdicts
│   └── rules.py             # Type rule engine
├── estimation/              # Resource estimation subpackage
│   ├── estimator.py         # GNNResourceEstimator (## Time classifier)
│   ├── strategies.py        # Math utilities
│   ├── report_html.py       # HTML reporting
│   └── report_markdown.py   # Text reporting
├── processor.py             # Public checking facade
├── resource_estimator.py    # Resource estimator CLI facade
├── estimation_strategies.py # Re-export of estimation.strategies; warns on import, removal scheduled
├── analysis_utils.py        # Removal scheduled (warns on import): variable/connection/complexity helpers
├── output_utils.py          # Per-file + cross-file report renderers
├── visualizer.py            # Mosaics, pies, radars, baseball cards
├── cli.py                   # `python -m type_checker.cli` entry point
└── mcp.py                   # MCP tool registration
```

## Type Checking Rules

1. **Variable type consistency** — All variables must have declared types matching usage
2. **Matrix dimension agreement** — Transition/observation matrix dimensions must match state/observation counts
3. **Probability normalization** — Each conditional distribution sums to 1.0 over its outcome axis (within tolerance)
4. **Prior compatibility** — Prior distributions must match model structure
5. **B-orientation contradictions** — `[GNN-E002]` flags contradictory axis-order comments or undeclared row-stochastic-only slices. For an explicit `b_tensor_order`, the checker tests each probability sum over the declared next-state axis and reports invalid mass as `GNN-E007`. These diagnostics are warnings by default and errors in `strict_mode`
6. **Parameter shape contradictions** — `checking.dimensions.parameter_shape_errors` reads every `InitialParameterization` value with the shared matrix-literal reader (`gnn.schemas.matrix_literal`) against its integer `StateSpaceBlock` declaration; a value whose shape contradicts the declaration is a `[GNN-E002]` error in every mode, the same check `gnn validate` runs. A strict directory run fails on any `[GNN-E002]` error

### Explicit observation kernels

For a single hidden state variable, a numeric rank-three `A` with a control
uses `a_tensor_order: action_observation_state` in `ModelParameters`. The
declaration determines roles even when a state, action or outcome count
coincides. The checker validates each outcome column for fixed action and
state. Shape or order contradictions use `GNN-E002`, and invalid probability
mass uses `GNN-E007`. An array of dimensions alone cannot establish the
meaning of a numeric table. Shape-only callers retain their existing
compatibility check.

The [Power calculation](../../../docs/downstream/active-inference-power.md)
gives an exact example where replacing a joint action and state law with
independent marginals changes the observation prediction.

## Resource Estimation

- Memory requirements per model (estimated from matrix dimensions)
- Computational complexity classification (O(n²), O(n³))
- `## Time` section classified as Static / Dynamic / Hierarchical
- Recommended framework based on model scale

## Input

- GNN files re-parsed directly from the target directory (no Step 3 artifacts consumed)
- Inside a pipeline run, the run's immutable model selection, projected by the
  injected `select_sources` (`SourceSelection`; Step 5 passes
  `gnn.pipeline.run_context.selected_model_sources`)

## Directory outcome

`GNNTypeChecker.validate_gnn_files` returns literal `True`, integer `2`,
or literal `False`. The typed method `validate_gnn_files_outcome` reports
`PASSED` (exit 0), `WARNINGS` (exit 2 for invalid files or no files) or
`FAILED` (exit 1 for a processing exception or a strict-mode `[GNN-E002]`
error). `TypeCheckOutcome.from_sentinel` requires literal `True` for an
untyped clean result.

## Output

- `type_check_results.json` — Type errors, warnings, and resource estimates
- `type_check_summary.md` — Markdown summary with inline card images
- `type_check_summary.json` — Typed validation summary (counts, complexity tiers, totals)
- `visualizations/cards/<model_name>_card.png` — Per-model trading cards
- `resource_estimates/` — `resource_data.json` + `resource_report.md` (when `--estimate-resources`)
- Exit code: 0 (clean), 1 (errors), 2 (warnings only)
