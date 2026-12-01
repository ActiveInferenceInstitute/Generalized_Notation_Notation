# Type Checker Agent Documentation

`validate_gnn_files(..., file_workers=N)` uses bounded spawned file jobs for
validation and type analysis. The default remains 1. Each process owns its
checker; the parent preserves ordered aggregation and exclusively writes
receipts, plots and resource reports. Keep the immutable selected view and
source hashes authoritative, and check cancellation/deadlines before
scheduling and publication. Multiworker pipeline steps use their supervised
subprocess so descendant cleanup precedes output lease release.

The type checker is in the reader/core layer: it never imports `gnn.pipeline`
or `gnn.processing`. The pipeline layer injects model-source discovery:
`validate_gnn_files(..., select_sources=...)` takes a `SourceSelection`
(Step 5 passes `gnn.pipeline.run_context.selected_model_sources`), which
projects the run's immutable selection while a run context is active.
Standalone calls (no run context, or no selection injected) discover the
directory with the shared filename rule `gnn.utils.model_sources`, and the
deadline and source hashes come from the standard-library run-context leaf
`gnn.utils.runtime_safety.run_context`.

## Agent Identity
**Name**: GNNTypeChecker
**Role**: Structural Analyst & Resource Forecaster
**Domain**: GNN Pipeline Step 5 (`src/gnn/type_checker/`)
**Status**: Production Ready
**Version**: [pyproject.toml](../../../pyproject.toml) (canonical)

## Capabilities
The Type Checker agent provides a rigorously unified structural mapping layer ensuring that no invalid matrix parameters propagate into mathematical execution layers. It functions flawlessly under the Active Inference ontology.

- **Unified Structural Evaluation**: Validates core matrix shapes iteratively mapping elements utilizing active inference domain-specific terminology (`Categorical`, `Dirichlet`, `POMDP`).
- **Content-Level Validation**: `GNNTypeChecker.validate_content(content, *, source_name, strict)` validates a spec string directly — no file on disk required — for MCP callers and in-memory pipelines.
- **Strict-Mode Plumbing**: `GNNTypeChecker(strict_mode=True)` (and the `strict` kwarg on `validate_gnn_files` / `validate_single_gnn_file`) promotes B-orientation contradictions `[GNN-E002]` from warnings to errors; previously the constructor silently swallowed the flag.
- **Typed Directory Outcome**: `validate_gnn_files` returns `TypeCheckOutcome` (`checking/outcome.py`: `PASSED` / `WARNINGS` / `FAILED`, `exit_code` 0 / 2 / 1). It compares equal to the former `True` / `2` / `False` return value and tests the same way; identity tests use `TypeCheckOutcome.PASSED` or `.succeeded`. Step 5 returns `.exit_code`.
- **Parameter Shape Contradictions**: an `InitialParameterization` value whose shape contradicts its declared dimensions is a `[GNN-E002]` error in every mode (`checking.dimensions.parameter_shape_errors`, read with the shared `gnn.schemas.matrix_literal` reader); a strict directory run fails on it.
- **Resource Estimation Pass**: `validate_gnn_files(..., estimate_resources=True)` (the documented `--estimate-resources` Step 5 option) now runs the resource estimator and writes `resource_estimates/resource_data.json` + `resource_report.md`.
- **Typed Validation Summary**: `summarize_type_check_results(results) -> ValidationSummary` aggregates a directory run into counts, complexity tiers, and totals; written to `type_check_summary.json` alongside the Markdown summary.
- **Deep Analytics Proxy**: Evaluates computational limits intrinsically. Leverages advanced floating point operations mapping, RAM profiling, and dense dimensionality scaling metrics straight from `estimation_strategies.py`.
- **Trading Card Embeds**: Deploys bespoke graphical generation. Extracts isolated mathematical contexts mapping validation validity, warnings, dimensions, and complexities into highly detailed trading-card style visual reports.
- **Visual Dashboards**: Tracks aggregate data via holistic Pie charts and colored Mosaics identifying total stability of a complete pipeline run instantly.

## Component Flow

*   **`checking/core.py`**: The main execution node (`GNNTypeChecker`). Iteratively tests directories full of models simultaneously locking dimensions down completely. Connects to the estimation subsystem for advanced math.
*   **`checking/sections.py`**: Pure, section-scoped content extraction (`extract_markdown_section`, `parse_resource_connections`, `section_presence`, `detect_time_dynamics`) shared by the checker and the estimator so connection operators in prose are never mistaken for real edges.
*   **`checking/summary.py`**: `ValidationSummary` TypedDict + `summarize_type_check_results` — the typed aggregation consumed by reports and downstream steps.
*   **`checking/dimensions.py`**: Dimensionality extraction and POMDP matrix constraint checking (incl. B-orientation verdicts).
*   **`estimation/estimator.py`**: A specialized computational layer (`GNNResourceEstimator`) evaluating edge densities and variable bounds simulating raw hardware execution strains; classifies `## Time` as Static/Dynamic/Hierarchical.
*   **`visualizer.py`**: Natively generates `[model_name]_card.png` files rendering trading cards, dropping previews directly into `type_check_summary.md` via inline images to ensure highly legible output execution states.

## Verification Status
The unit testing infrastructure (`tests/type_checker/`) tests the real active classes inside the `checking/` and `estimation/` subpackages directly, including pipeline orchestration flows, content validation, strict-mode promotion, and stability metrics.

---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
- **[SKILL](SKILL.md)**: Capability API
