# GNN Performance Guide

Performance work should begin with a measured run. The pipeline exposes resource
estimation, profiling, explicit framework selection, execution workers, and output
scoping; it does not expose a generic cache, memory-limit, streaming, or optimization
flag layer.

## Measure a focused run

```bash
uv run python src/gnn/main.py \
  --target-dir input/gnn_files \
  --output-dir output/performance-baseline \
  --only-steps "3,5,11,12" \
  --profile \
  --verbose
```

Use a small model directory for repeatable comparisons. Record the command, Python/uv
versions, selected frameworks, and the generated pipeline summary. Do not turn one
local timing into a general performance guarantee.

## Native cpomdp finite-candidate baseline

GNN v5.3.0 generated the released finite-candidate fixture with three state
dimensions, two observation dimensions, one control dimension, three authored
policies of horizon nine, four cycles, and seed 19. The measurement ran on one
Linux x86-64 CPU with CPython 3.14.10, `cpomdp==0.5.1`, and `jax==0.12.0.1`.
Three fresh processes and three subsequent runs in a single warmed process
used the same fixture and policy order. [Raw measurements and runtime identity](cpomdp-finite-baseline-v5.3.0.json)

| Scope | Median simulation wall | Median time logged by XLA compilation | Median score call without compilation | Largest process peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Fresh process, three trials | 4.485 s | 3.669 s | 0.208 ms | 321.1 MB |
| Repeated in-process run, three trials | 0.916 s | 0.803 s | 0.178 ms | 330.4 MB |

The scorer compiled once on the first scoring call of every warm invocation.
All seven runs, including warm-up, produced identical result payloads after
removing measurement fields. The largest absolute error against the independent
NumPy filter and score calculation was `7.99e-15`. The receipt retains the
logged compiler events and observed process resource bounds. Corresponding
XLA durations and wall times describe this instrumented fixture on this host.
[Released NumPy reference and fixture](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/8db7dab691a9707854f7aa9622b3e2c269383332/tests/render/test_cpomdp_finite_controls.py)

## Estimate model resources

```bash
uv run python src/gnn/5_type_checker.py \
  --target-dir input/gnn_files \
  --estimate-resources \
  --verbose
```

Large dense transition tensors can grow cubically with state size. Use the scaling
orchestrator's preflight limits before generating large studies:

```bash
uv run python scripts/experiments/run_pymdp_gnn_scaling_analysis.py --help
```

## Select the backend and scope outputs

```bash
# Render only one backend.
uv run python src/gnn/11_render.py \
  --target-dir input/gnn_files \
  --output-dir output/pymdp-run \
  --frameworks pymdp \
  --strict-framework-success

# Execute only that run's artifacts.
uv run python src/gnn/12_execute.py \
  --target-dir input/gnn_files \
  --output-dir output/pymdp-run \
  --render-output-dir output/pymdp-run/11_render_output \
  --frameworks pymdp \
  --execution-workers 2 \
  --timeout 1200
```

`--execution-workers` parallelizes rendered scripts, not timesteps inside one
simulation. `--distributed --backend ray` or `--distributed --backend dask` selects
the optional distributed dispatcher when its dependency is installed.

## Reduce expensive work

Use explicit step selection rather than undocumented optimization flags:

```bash
# Parse and type-check only.
uv run python src/gnn/main.py --only-steps "3,5" --estimate-resources --verbose

# Skip visual and LLM work for a validation loop.
uv run python src/gnn/main.py --only-steps "3,5,6" --skip-llm --verbose

# Disable Step 16 GridWorld animation artifacts.
uv run python src/gnn/main.py --only-steps "16" --no-animations --verbose
```

## Inspect results

- Pipeline summary: `output/<run>/00_pipeline_summary/pipeline_execution_summary.json`
- Step summaries: `output/<run>/<step>_output/`
- Execution details: `output/<run>/12_execute_output/`

Use `python -m json.tool` or `jq` to inspect generated JSON. Compare runs only when
input models, selected steps, framework availability, and output scope are held
constant.

## Open the dashboards

- `output/<run>/00_pipeline_summary/performance_dashboard.html` — a self-contained D3
  performance dashboard written beside the final summary by
  `gnn.pipeline.summary_wiring._write_performance_dashboard`, from
  `src/gnn/pipeline/performance_dashboard.template.html`.
- `output/<run>/20_website_output/index.html` — the run's Step 20 website dashboard
  (execution summary, artifact browser, per-step memory receipts); see the
  [20_website module guide](../gnn/modules/20_website.md).

Both open directly from disk (`file://`) with no server or network access.

## Related references

- [Resource metrics](../gnn/operations/resource_metrics.md)
- [Setup](../SETUP.md)
- [Pipeline](../pipeline/README.md)
- [Troubleshooting](../troubleshooting/README.md)

## Python 3.15 processing

See [backend profiling and headless processing](python315_backend.md) for isolated commands, measured scope and sampling availability.
