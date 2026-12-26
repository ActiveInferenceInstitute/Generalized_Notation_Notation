# Engineering RxInfer.jl with Generalized Notation Notation (GNN)

## Overview

This document details how GNN specifies, renders, and executes genuine
`RxInfer.jl` models. The canonical renderer (`src/gnn/render/rxinfer/rxinfer_renderer.py`)
turns an admitted GNN POMDP specification into an executable Julia script. The
script imports a shared `@model` definition and solves it with `infer()` under
the committed Julia environment.

## The Genuine Pipeline

The pipeline has three main components:

1.  **The GNN Specification**: A `canonical_pomdp_v1` model description
    (`input/gnn_files/**`) with the canonical matrices `A, B, C, D` over
    states, observations, and actions.
2.  **The Rendered Julia Script**: `rxinfer_renderer.py` emits
    `output/11_render_output/<model>/rxinfer/<model>_rxinfer.jl`, which imports
    the model it needs. The shared categorical POMDP model has this structure:

    ```julia
    @model function pomdp_model(y, A, B, D, u, T)
        s[1] ~ Categorical(D)
        y[1] ~ DiscreteTransition(s[1], A)
        for t in 2:T
            s[t] ~ DiscreteTransition(s[t-1], B[:, :, u[t-1]])
            y[t] ~ DiscreteTransition(s[t], A)
        end
    end
    ```

    Hidden states evolve via `DiscreteTransition` (the `B` matrices) and are
    emitted through the likelihood matrix `A`. This is genuine RxInfer.jl
    variational message-passing — not a hand-rolled step simulator.
3.  **The Runner / Environment**: `src/gnn/execute/rxinfer/` executes the script
    with Julia 1.13.5 under the committed project.

### Inference

The rendered script calls `infer()` with `free_energy = true`:

```julia
result = infer(
    model = pomdp_model(A=A, B=B, D=D, u=action_seq, T=T_infer),
    data  = (y = observation_seq,),
    free_energy = true
)
```

`result.posteriors[:s]` yields real posterior beliefs and `result.free_energy`
feeds the `variational_free_energy` trace (genuine values, previously
`Float64[]`). EFE and policy selection remain custom logic outside RxInfer's
domain.

### Environment & Reproducibility

- [Instantiate the committed project](../SETUP.md#julia-targets) with Julia
  1.13.5 on a checkout with the RxInfer 6.4.0 lock (GraphPPL 5 and ReactiveMP 7.2).
  The published `v2026.12.16` tag still uses the RxInfer 6.1.0 lock.
- The runner invokes `julia --startup-file=no --project=src/gnn/execute/rxinfer <script>`.
- `setup_environment.jl` uses `Pkg.activate()` + `Pkg.instantiate()` — there is
  **no runtime `Pkg.add`**.
- Each script calls `Random.seed!(seed)` before inference and records the seed and
  script SHA256 in `runtime_metadata` (`uses_real_rxinfer: true`), giving
  byte-identical results across runs with the same seed.

### Validation

An earlier RxInfer corpus reported 30/30 exemplars rendered and executed
(27 discrete + 3 continuous). That count is not a result for this locked
profile. For current coverage, use the [model index](../../input/gnn_files/INDEX.md),
the run's Step 11 and Step 12 summaries and the
[native numerical checks](../../src/gnn/execute/rxinfer/README.md#rxinfer-6-migration-and-native-verification).
Inspect `inference_converged` and `vfe_present` in the inference result where
the model contract emits them.

## Retired TOML approach

Earlier versions of the pipeline rendered a `config.toml` and used the
`multiagent_trajectory_planning/` example with a GNN-generated `config.toml` as a
drop-in replacement for a hand-written one. That path is retired:

- `toml_generator.py` and `render_gnn_to_rxinfer_toml` are gone — deleted, not deprecated.
  Nothing emits a `DeprecationWarning` because there is no callable left to emit one; the
  `rxinfer_toml` target is refused inside `render_gnn_spec`. What survives is the helper
  layer, migrated to `src/gnn/render/rxinfer/model_contracts.py` because topology contract
  tests pin it.
- The `Multiagent_GNN_RxInfer.jl` validation script and the TOML-based workflow it
  described are no longer the supported path.

The genuine `@model` + `infer()` pipeline above is the only supported render and
execute path.

## How to Run the Pipeline

First instantiate the [committed Julia environment](../SETUP.md#julia-targets).
From the repository root, warm all the required Julia modules before the
pipeline's 30-second readiness check. Use `uv` 0.13.6 to sync the frozen
Python 3.14 environment (see [setup requirements](../SETUP.md#requirements))
before running the example with `--no-sync`:

```bash
julia --startup-file=no --project=src/gnn/execute/rxinfer \
  -e 'using RxInfer, JSON, Distributions, StatsBase, GnnRxInferModels'
uv sync --frozen --no-dev --python 3.14
uv run --frozen --no-sync gnn run --only-steps 11 12 \
  --target-dir input/gnn_files/basics --frameworks rxinfer \
  --output-dir output/rxinfer-example
```

For completed simulations, Step 12 collects `rxinfer_simulation_v1` results
under `12_execute_output/<model>/rxinfer/simulation_data/simulation_results.json`
in the chosen output directory.

## Conclusion

GNN provides a single canonical source of truth that reaches genuine RxInfer.jl
inference through `@model` + `infer()`. The committed Julia environment and
seeded, digest-tracked execution make the result reproducible, modular, and
robust across models and runs.

There are connections to CEREBRUM and other topics, via GNN as well as
directly/separately.
