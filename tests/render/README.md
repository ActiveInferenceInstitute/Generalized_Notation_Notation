# Render Tests

Pytest coverage for `src/gnn/render/`.

This folder contains module-focused tests for render processors, framework generators, MCP wiring, and renderer contracts.

## Test Files

- `test_activeinference_matrix_formatting.py` — ActiveInference.jl renderer helper functions: robust conversion of Python data structures (lists, tuples, nesting) to Julia matrix literals.
- `test_continuous_public_contract.py` — public continuous dispatch and execution output contracts.
- `test_continuous_renderers.py` — continuous (linear-Gaussian) branch of the JAX / NumPyro / PyTorch / Stan renderers. The [OU prediction checks](../../docs/gnn/advanced/ou_prediction.md) condition on every prefix and test two incorrect transition laws.
- `test_discopy_improvements.py` — DisCoPy translator error handling and setup reporting under differing DisCoPy/JAX availability.
- `test_discopy_symmetry_contract.py` — DisCoPy matrix permutation metadata and dimension-mismatch rejection contract.
- `test_fep_bridge_render.py` — accepted FEP bridge source renders through both public structured inputs.
- `test_framework_availability.py` — framework availability gating in the canonical render registry.
- `test_generators_coverage.py` — generator coverage across the renderer backends (bnlearn, pymdp, ActiveInference.jl, and peers).
- `test_jax_factorized_pipeline.py` — Kronecker-factorized pipeline integration (MAJ-02): numbered pipeline route for factor-separable GNN specs.
- `test_jax_renderer.py` — live generated-script checks for the JAX renderer.
- `test_pomdp_contract_types.py` — TypedDict contracts and the `ModelKind` enum in `pomdp_contract.py`.
- `test_pomdp_renderer_regressions.py` — regression tests for canonical POMDP rendering edge cases.
- `test_render_cli_targets.py` — mechanical guard for the renderer CLI target choices and their dispatch branches.
- `test_render_contracts.py` — contract tests for render shared helpers and processor policy.
- `test_render_integration.py` — render integration with the pipeline: rendered output is consumable by downstream steps.
- `test_render_mcp_wiring.py` — MCP wiring: signature and return-shape parity between MCP tool adapters and the render API.
- `test_render_numpyro_stan.py` — end-to-end render tests for the NumPyro and Stan backends (GNN → render → compile check).
- `test_render_overall.py` — module-level aggregate coverage across render targets.
- `test_render_performance.py` — performance characteristics of code generation and rendering.
- `test_render_process_discovery.py` — `process_render` recursive discovery of nested exemplar GNN files.
- `test_render_pytorch_renderer.py` — focused tests for the PyTorch render backend.
- `test_render_receipt_reliability.py` — render receipts must not count retries or earlier runs twice.
- `test_render_stan.py` — tests for the Stan renderer component.
- `test_rxinfer_efe_correctness.py` — expected-free-energy formula correctness in generated RxInfer code.
- `test_rxinfer_model_strategies.py` — RxInfer `ModelKind` detection and strategy dispatch regressions.
- `test_rxinfer_multiagent_contract.py` — RxInfer multi-agent key handling and agent-count contract.
- `test_rxinfer_viz_log_contract.py` — RxInfer.jl visualization and structured-logging block contracts.
- `test_stigmergic_multi_agent.py` — native stigmergic multi-agent compilation contract (MAJ-03).
- `test_toml_matrix_parser.py` — parenthesized-tuple matrix parsers in `src/gnn/render/rxinfer/toml_generator.py`.

The [source numerical witness suite](test_source_numerical_witnesses.py) reads an
explicit, restricted source subset independently of production extraction. Native
bnlearn filtering is selected by `needs_bnlearn`; generated JAX filtering runs in
the ordinary dev environment. The [E4 contract](../../docs/development/remaining_roadmap_contracts.md#e4-independent-semantic-witnesses)
owns precision, conditioning, exclusions and acceptance boundaries. These finite
fixtures do not prove universal translation equivalence or refresh Lean evidence.

## Reproduce the renderer tests

Run from the repository root. The discrete prediction cases import PyTorch
directly, so include the locked `torch` extra alongside `dev`. The focused
[OU example](../../docs/gnn/advanced/ou_prediction.md) needs only the JAX
dependencies already in `dev`.

The joint Gaussian tests check the exact Julia version selected by the
[RxInfer workflow](../../.github/workflows/rxinfer.yml). Put the official
Julia **1.13.5** distribution on `PATH`. [GridWorld](../../.github/workflows/gridworld.yml)
and [renderer acceptance](../../.github/workflows/render-acceptance.yml)
check the same distribution. Renderer acceptance uses Julia for syntax
checks without instantiating a model project.

The [runtime check](../../.github/check_julia_runtime.jl) compares Julia and
its bundled package identities with both RxInfer projects, ActiveInference.jl
and the trajectory example. It then queries the loaded libcurl, libcrypto, PCRE2
and zlib libraries, checks that they resolve inside the Julia distribution
and records their file hashes. A system package manager can link different
libraries even when `julia --version` agrees. The check covers these four
libraries only. It cannot establish the identity of all optional artifacts
or the numerical behaviour of the models.

Instantiate the committed RxInfer project in a fresh depot. Load all
the modules used by the Step 12 dependency probe before running pytest.
First compilation of the plotting and model packages can exceed the
probe's 30-second limit. Keep the project and both lock files unchanged.

```bash
JULIA_LOAD_PATH=@stdlib julia --startup-file=no --history-file=no .github/check_julia_runtime.jl
julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=src/gnn/execute/rxinfer -e '
    using RxInfer, JSON, Distributions, StatsBase, Plots, GnnRxInferModels
    @assert VERSION == v"1.13.5"
    @assert pkgversion(RxInfer) == v"6.1.0"
'
git diff --exit-code HEAD -- uv.lock src/gnn/execute/rxinfer/Project.toml src/gnn/execute/rxinfer/Manifest.toml
```

A depot with the exact dependencies already installed can start at the
import check. Run the suite with skip reasons visible and record which
optional tools actually ran.

```bash
uv run --locked --extra dev --extra torch python -m pytest tests/render/ -q -rs
```
