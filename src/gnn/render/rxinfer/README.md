# RxInfer.jl Render Module

This module renders validated GNN POMDP specifications to executable RxInfer.jl scripts.

## Public Surface

- `render_gnn_to_rxinfer(gnn_spec, output_path, options=None)`
- Step 11 calls this renderer through `render.pomdp_processor.POMDPRenderProcessor`.
- `render_gnn_spec(..., "rxinfer", ...)` routes to the same canonical renderer for POMDP specs.

## Fixed traces with observed parents

When a transition depends on the previous observed outcome, its last axis can
look exactly like an action axis. `TimedCategorical` uses the declared name,
role and time on every axis. The same method represents a response whose
likelihood depends on a choice observed earlier in the same slice.

From the repository root, use [the recorded-choice model](../../../../tests/render/fixtures/timed/choice-3.md).
Use a Julia environment with RxInfer, Distributions and JSON. The checked
scientific profile uses Julia 1.13.2 with RxInfer 6.1.0. A second run uses Julia 1.12.7.

```bash
model=tests/render/fixtures/timed/choice-3.md
uv run --frozen --no-sync gnn validate "$model" --strict
uv run --frozen --no-sync gnn render "$model" --framework rxinfer --output output/choice.jl --json
julia --startup-file=no --project=src/gnn/execute/rxinfer output/choice.jl
```

The standalone script prints one `gnn_timed_categorical_v1` JSON object.
It reports inference mode, Julia and RxInfer versions, source axes, state
order, prefix probabilities, likelihood, filtered and smoothed joint
distributions and one-step forecasts. This opt-in route ends with the
standalone replay. The standard Step 12 simulation schema and its plots
apply to the simulation strategies described below.

### Authoring a trace

Use a single GNN v1 ActInfPOMDP Markdown source. Alongside `ModelName`,
`GNNSection`, `GNNVersionAndFlags`, `StateSpaceBlock` and `Connections`,
include an unfenced JSON object in a `## TimedCategorical` section.
`ModelAnnotation` is optional. Each state has a corresponding `_next`
variable. The renderer checks variable lines and directed edges against
the projection returned by `gnn.render.processor.parsing.timed_declarations`.
Check the ordered axes at render time even after ordinary syntax validation.

| Field | Meaning |
|---|---|
| `profile`, `storage` | A label and the literal `first-axis-fastest`. The label has no effect on routing. |
| `state_order`, `domains` | Ordered latent names and all variable cardinalities. The rightmost factor changes fastest in joint output vectors. |
| `action`, `choice`, `outcome` | One control name, an optional observed choice name or JSON null, and one observed outcome name. |
| `prior` | An independent probability vector for each latent factor. |
| `tables` | One table per latent or observed child. Every table supplies an ordered `axes` array and a flat `cells` array. |
| `trace` | Zero-based observed indices for every slice and one control per intervening edge. |
| `utility` | Finite utility per outcome in index order. The reported objective is expected utility. |

Each axis has a `name`, `role` (latent, action or observed), `offset` and
`size`. The first axis is the child. Latent children have offset 1. Every
parent and observed child has offset 0. A transition can read any current
latent factor, observed variable or control. The choice reads latent
factors. The outcome can additionally read the current choice. This order
excludes cycles. For `A[r,x,q,y]` one contiguous column gives the outcome
law with the other three indices fixed. Encode probabilities as rational
or decimal strings or integer zero and one. Every column must sum exactly
to one. Floating point probabilities are rejected.

The dense path admits 1–16 factors, 2–64 observations, at most 256 values
per variable, and at least two values for an explicit choice. Table size,
dense output and forecast work each have a one-million-cell limit. The
renderer rejects impossible evidence and zero-mass candidate choices.
RxInfer requires at least two joint latent states. Other backends return `unsupported-timed-categorical`. Existing action-only
and Kronecker models keep their original routes.

### Reading and checking a forecast

The joint observation index is `q * outcome_size + r`. On a known history,
the compound emission multiplies the choice and outcome likelihoods.
A forecast advances through the final feedback under each possible control.
For an entry keyed by `u,q`, `intervene` selects an outcome kernel and
`observe` also reweights the predicted states by the likelihood of the
choice. Check `choice_mass` before interpreting a conditional score.
This one-step calculation does not optimize a policy or evaluate expected
free energy.

The program checks each prefix likelihood, each filter, all smoothed
states and each forecast with independent high-precision arithmetic on
the emitted arrays. A native probability floor can distort rare events.
An inconsistency aborts the program before it prints a result. The
relative tolerance is 1e-9. Probability vectors and utility scores also allow absolute
error of 1e-11. The [native comparison](../../../../tests/render/test_timed_rxinfer.py)
uses independently enumerated expectations. Supply a fresh output directory.

```bash
uv run --frozen --no-sync python tests/render/test_timed_rxinfer.py \
  --project src/gnn/execute/rxinfer --out output/timed-validation
```

## Contract

The renderer consumes `canonical_pomdp_v1` data:

- `A`: observation likelihood, shape `(observation, state)`
- `B`: transition tensor, shape `(next_state, previous_state, action)`
- `C`: observation preferences
- `D`: initial hidden-state prior
- `E`: policy prior when present
- matrix provenance and runtime metadata

Generated scripts import RxInfer.jl and write `simulation_results.json`. The
per-kind strategies in `model_strategies.py` run `infer()` and report VFE for
the `rxinfer_simulation_v1` result family. Fixed-input joint Gaussian filtering
reports its own covariance-focused result schema without a VFE trace.

| ModelKind | Strategy | Generated model |
|---|---|---|
| FLAT | `FlatStrategy` | `pomdp_model` — batch smoothing, or per-timestep filtering when `inference_mode: online` is declared in ModelParameters (or passed as a render option) |
| HIERARCHICAL | `HierarchicalStrategy` | `hierarchical_pomdp_model` for two-level exemplars (context latent coupled into the fast prior, mean-field constraints + initialization); 3+ declared levels render as the documented joint composition |
| FACTORED | `FactoredStrategy` | `factored_pomdp_model` — native mean-field two-factor model with multi-parent likelihood (`DiscreteTransition(s1, A_m0, s2)`), per-factor posteriors. Other factored layouts receive a typed `unsupported-rxinfer` refusal rather than a joint composition |
| CONTINUOUS | `ContinuousStrategy` | `continuous_pomdp_model` — linear-Gaussian state space (F/H/Q/R + Gaussian prior from InitialParameterization); beliefs are posterior means, sign-agnostic VFE validation |
| LEARNING | `LearningStrategy` | `learning_pomdp_model` — likelihood matrix A learned as a latent `DirichletCollection` from `dirichlet_A` pseudo-counts; reports learned-A mean and prior/posterior distance to the true A |
| MULTI_AGENT | `MultiAgentStrategy` | native compilation when >= 2 complete agent groups are declared: one genuine `pomdp_model` inference per agent (no joint expansion), then a post-hoc `env_signal` trace (deposit + decay) explicitly stamped as not latent-inferred/action-conditioned; specs without per-agent matrices keep the documented joint composition with the true kind stamped |

The retired TOML emitter (`toml_generator.py`) was deleted; the topology
parsing helpers live on in `model_contracts.py`, pinned by contract tests.


The strategy templates do not admit every specification with the same model kind.
Current semantic hierarchical/planning contracts, nonstationary transitions,
hybrid continuous compositions and incomplete native agent
blocks return explicit unsupported outcomes. The hierarchical native template is
exercised with nonsemantic synthetic fixtures; it does not establish execution of
the authored temporal-hierarchy exemplars. See the maintained
[scientific contracts](../../../../docs/development/backend_scientific_contracts.md) and current render receipts.

The `gnn_joint_gaussian_filter_v1` route conditions an explicitly coupled
two-agent Gaussian on fixed observations using native RxInfer updates. See the
[joint filtering guide](../../../../docs/gnn/implementations/rxinfer.md#two-coupled-gaussian-agents)
for the input and evidence contract.

## Generated-script outputs

Each rendered `<model>_rxinfer.jl` script emits a required result file and up to
two families of *best-effort* artifacts when the surrounding tooling is present.
The required payload is always written; the optional artifacts are guarded so that
a missing plotting/logging dependency can **never** cause execution failure.

### Required — `simulation_results.json`

The script always writes `simulation_results.json` in the execution working
directory, serialized with schema `rxinfer_simulation_v1`:

- `schema_version`, `success`, `framework`, `model_name`, `num_timesteps`
- `observations_by_modality`, `hidden_states_by_factor`, `actions_by_control_factor`
- `beliefs_by_factor`, `expected_free_energy`, `efe_per_action`, `policy_posterior`
- `observations`, `true_states`, `actions`, `beliefs`
- `variational_free_energy` (genuine VFE trace from `infer()` `free_energy`; previously `Float64[]`)
- `model_parameters` (matrix shapes and dimensions)
- `matrix_provenance` and `runtime_metadata` (seed, script SHA256, `uses_real_rxinfer: true`, schema version, RxInfer/Julia versions)
- `validation` (belief validity, normalisation, action range) and `metrics`

Step 12 `main()` returns a non-zero exit code if `validation.all_valid` is false, so
invalid inference is surfaced without suppressing the result payload itself.

### Optional — structured simulation log

When enabled, the rendering emits structured runtime tracing alongside the result:

```text
simulation.log          # human-readable chronological trace
simulation_log.json     # machine-readable structured events
```

These capture inference progress, per-step belief updates, expected-free-energy
values, and the validation outcome. They are **best-effort**: if logging is disabled
or the target cannot be opened, the script warns and continues writing
`simulation_results.json` normally.

### Optional — Julia-native Plots PNGs

When Julia Plots rendering is available, the script may additionally emit native
`Plots.jl` figures:

```text
belief_evolution.png    # belief posteriors over time
efe_over_time.png       # expected free energy over time
policy_posterior.png    # softmax policy posterior over actions
```

These are **best-effort** and optional — absence of `Plots.jl` (or any plotting
failure) is caught and logged, never propagated as a run failure. They complement
(and do not replace) the Step-16 matplotlib analysis PNGs described in
[`src/gnn/analysis/rxinfer/README.md`](../../analysis/rxinfer/README.md).

## Outputs

```text
output/11_render_output/<model>/rxinfer/
├── <model>_rxinfer.jl
└── README.md
```

Step 12 collects runtime outputs into:

```text
output/12_execute_output/<model>/rxinfer/simulation_data/simulation_results.json
```

Guarded best-effort artifacts (`simulation.log`, `simulation_log.json`, and the
Julia-native Plots PNGs) are collected into the same
`output/12_execute_output/<model>/rxinfer/` tree when present.

## Verification

```bash
julia --startup-file=no --project=src/gnn/execute/rxinfer -e 'using RxInfer, JSON, Distributions, StatsBase'
uv run --extra dev python -m pytest tests/pipeline/test_pomdp_gridworld_cross_framework.py -q --tb=short
```

### Fixed-trace categorical factor graphs

Pass a `factor_trace` option to `RxInferRenderer.render_file` to select the
fixed-trace compiler for a GNN file with source-owned tensors. The contract
provides `state`, `observed` and `control` maps of names to domain sizes,
one `prior` parameter name per state factor, and `emission` and
`transition` maps of child names to pairs of parameter names and ordered
parent names. The `trace` maps observation and control names to equally
long, zero-based sequences. Use emission dependency order for observed
parents. Put the child dimension first in every tensor. The transition
child is at slice t+1 and all its parents are at slice t.

The compiler first validates the selected source through the normal
extractor. It then lowers the named axes to a finite joint chain for that
trace. For each slice the evidence likelihood is the product of the
observed factors' conditional probabilities. Each transition law
conditions on that slice's actual control and observation values. The
tensors may contain decimal rounding errors up to 0.001 in a column sum.
The compiler normalizes those columns before computing their products.
Zero probabilities remain zero. A positive product that underflows to binary64
zero fails compilation.

Execute the emitted script in an environment with RxInfer, Distributions
and JSON. Its `gnn_factor_trace_v1` result returns each slice's exact joint
smoothing distribution, the trace likelihood and the ordered joint-state
assignments. The generated program checks its likelihood and posterior
against a forward/backward calculation (relative tolerance 1e-8 and
posterior absolute tolerance 1e-10). The contract accepts trace lengths
from 2 through 64 and
bounds the dense joint expansion to one million cells. This route evaluates
fixed evidence. Policy evaluation and simulation use separate contracts.
