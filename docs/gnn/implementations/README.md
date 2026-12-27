# GNN Implementations Documentation

**Version**: canonical in [pyproject.toml](../../../pyproject.toml)

**Last Updated**: 2026-12-24

**Status**: Maintained guides; experimental status and acceptance are backend-specific

**Pipeline steps**: 25 · **Renderers**: [framework registry](../../../src/gnn/render/framework_registry.py) · **Tests**: see [repository README](../../../README.md)

This directory contains documentation and references for the Implementations domain of Generalized Notation Notation (GNN).

## Backend admission

Choose a model from the [exemplar index](../../../input/gnn_files/INDEX.md),
then check the renderer's declared state space, model composition, dynamics,
and any named execution contract. The
[framework registry](../../../src/gnn/render/framework_registry.py) declares
these capabilities. Its maintained default set excludes experimental
`cpomdp` and `thrml`, which require explicit selection.

| Source contract | Backend boundary |
|---|---|
| Categorical | PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan and bnlearn accept categorical state space. Each backend has its own composition and inference limits. |
| Factored categorical state with several modalities | PyMDP, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan and THRML render the [factored inspection exemplar](../../../input/gnn_files/structured/factored_multimodality.md) through the shared joint composition. Each `A_*`/`C_*` matrix binds to its modality and each `B_*`/`D_*` matrix to its factor through the declared connections, then exact names. RxInfer.jl refuses layouts other than its native two-factor, two-modality model with `unsupported-rxinfer`; bnlearn refuses component matrices with `unsupported-bnlearn`. |
| Single linear-Gaussian block | JAX, RxInfer.jl, PyTorch, NumPyro, Stan and ngc-learn admit the state space. Consult the backend guide for filtering, sampling, and controller semantics. |
| Independent per-factor linear-Gaussian blocks | JAX admits the [factored exemplar](../../../input/gnn_files/continuous/factored_continuous_lgssm.md). |
| Explicit independent linear-Gaussian agents | JAX and RxInfer admit the [independent-agent exemplar](../../../input/gnn_files/continuous/independent_gaussian_agents.md). A shared flat Gaussian block plus an agent count leaves the agent semantics unspecified and is refused. |
| Explicit coupled linear-Gaussian agents | JAX and RxInfer admit the [two-agent joint filter](../../../input/gnn_files/continuous/joint_gaussian_agents.md) with declared joint axes and fixed observations and controls. Results preserve cross-agent posterior covariance. |
| Mixed categorical and linear-Gaussian parameters | The [hybrid exemplar](../../../input/gnn_files/continuous/hybrid_discrete_continuous.md) is classified as a composition and receives `unsupported-composition` from all current backends. |
| Nonstationary categorical transition | The Step 11/12 PyMDP route admits time-indexed and regime-switched transitions. The standalone PyMDP renderer does not implement the switching runner. |
| `block_reset_v1`, `timed_soft_controller_v1`, `episodic_contingent_v1` | The named block-reset hierarchy, timed soft controller, and contingent T-maze contracts require JAX. |

Step 11 records a refused model/backend pair as `unsupported` in
`render_processing_summary.json`, separately from render failures. Step 12
does not execute refused pairs. An explicit backend request can still leave
a run's required work incomplete. Even when a renderer emits a program,
execution depends on runtime readiness and the current run's execution
receipt.

## Available Documents

- **[PyMDP](pymdp.md)**: Native categorical Active Inference through the maintained `pymdp` Agent API; admitted composition and inference settings come from the renderer contract.
- **[NumPyro](numpyro.md)**: Discrete and continuous probabilistic programs with preserved numeric parameters; the continuous generator emits an online filter and a separate NUTS trajectory.
- **[PyTorch](pytorch.md)**: Discrete and continuous tensor programs with round-trippable scientific parameters and covariance-aware continuous output.
- **[JAX](jax.md)**: Native categorical and linear-Gaussian programs, with explicit factor, independent-agent, and coupled Gaussian routes.
- **[RxInfer.jl](rxinfer.md)**: Native Julia reactive inference over categorical and Gaussian model families; posterior traces retain factor/agent identity and their declared filtering or smoothing interpretation.
- **[ActiveInference.jl](activeinference_jl.md)**: Dedicated discrete-state Active Inference simulation in Julia (`ActiveInference.jl`).
- **[DisCoPy](discopy.md)**: String diagrams of the declared connections, with one box per connection. The program calculates no beliefs or actions (`discopy`).
- **[bnlearn](#bnlearn)**: Exact filtering of a finite categorical model with the declared probability tables and fixed actions (`bnlearn`).
- **[ngc-learn](#ngc-learn)**: A predictive coding circuit that settles to the linear-Gaussian filtering mean, checked against a Kalman filter (`ngclearn`).
- **[Stan](stan.md)**: Runnable HMM forward-algorithm programs (Dirichlet-prior A_est, NUTS or L-BFGS MAP) for discrete models and Kalman marginal-likelihood programs for continuous linear-Gaussian models, each with a cmdstanpy driver executed by Step 12 (`src/gnn/execute/stan/`).
- **[cpomdp](cpomdp.md)**: Experimental released-wheel linear-Gaussian filtering and admitted EFE control; explicit selection and resource receipts.
- **[THRML](thrml.md)**: Experimental released-wheel finite categorical Gibbs smoothing under fixed actions, independent components and bounded joint factor/modality composition, supervised execution, and sample-bound analysis. Structural zeros, continuous models, coupled agents, and hardware execution are outside this contract.

## Filtering and smoothing

Two correct programs can report different beliefs for the same model and the same
observations. A filtering belief uses the observations up to its own step. A
smoothing belief uses the whole sequence. Compare like with like before reading a
difference as an error.

![Two lines show the belief that the hidden state is right over 20 steps. The filtering line lags behind the smoothing line after each change, and the two meet at the last step. Dots from the THRML program follow the smoothing line.](figures/filtering_and_smoothing.png)

The model is
[two_state_bistable.md](../../../input/gnn_files/discrete/two_state_bistable.md)
with action 0 at every step. The dots are the output of the THRML program from GNN
2026.12.16, and the lines are a direct forward and backward calculation. The
[drawing script](figures/draw_figures.py) holds the observations and repeats the
calculation.

## bnlearn

[bnlearn](https://erdogant.github.io/bnlearn/) is a Python library for Bayesian
networks. GNN uses it to filter a finite categorical model exactly, with the
probability tables that the source file declares. The separate R package of the
same name is not used by this route.

### bnlearn: install and run

```bash
uv sync --frozen --python 3.14 --extra bnlearn
uv run --frozen --no-sync python src/gnn/main.py --only-steps "3,11,12" \
  --frameworks bnlearn --target-dir input/gnn_files/pomdp_gridworld \
  --output-dir output/bnlearn_check
```

Without the extra, Step 12 marks the program as skipped and prints the install
command.

### bnlearn: what the program calculates

1. The first belief conditions `D` on the first observation.
2. At each later step the program builds a small network, `S_prev -> S`,
   `Action -> S` and `S -> O`. It conditions the last belief on the action that was
   taken and the observation that arrived.
3. bnlearn answers each query. The result is a filtering belief, so it uses only
   the observations up to that step.

Actions are fixed. The program goes through the possible actions in turn, or uses
the sequence passed with `--transition-actions-json`. Observations are sampled
from the model unless `--observations-json` supplies them. `C` and `E` stay in the
output as source parameters. They do not affect the result, because no action is
chosen.

The graph comes from the GNN file. This route does not learn a graph from data.

### bnlearn: what it refuses

Continuous models, component matrices such as `A_m0`, several agents, levels,
learning and time-varying transitions are refused with a reason. So are missing or
malformed `A`, `B` or `D`. The size limits are in the
[renderer notes](../../../src/gnn/render/bnlearn/README.md).

### bnlearn: source

| Stage | Module |
|---|---|
| Rendering | [src/gnn/render/bnlearn/](../../../src/gnn/render/bnlearn/README.md) |
| Execution | [src/gnn/execute/bnlearn/](../../../src/gnn/execute/bnlearn/README.md) |
| Contract test | [test_bnlearn_source_contract.py](../../../tests/render/test_bnlearn_source_contract.py) compares the beliefs with an independent forward filter |

For the mapping between Bayesian networks and GNN, see
[bnlearn and GNN](../../bnlearn/bnlearn-gnn.md).

## ngc-learn

[ngc-learn](https://ngc-learn.readthedocs.io/en/latest/) is a Python library for
simulating neural circuits that learn. The GNN route is much narrower than the
library. The generated program builds one small predictive coding circuit from
ngc-learn components and lets it settle at each time step:

| Component | Role |
|---|---|
| `RateCell` | Holds the state estimate. Its Gaussian leak is the prior. |
| `StaticSynapse` | Turns the estimate into a prediction of the observation |
| `GaussianErrorCell` | Holds the difference between observation and prediction |
| `StaticSynapse` | Carries that error back to the rate cell |

At rest, the circuit holds the mean of the Bayesian posterior. The program runs
a Kalman filter beside it, which supplies the covariance and checks the mean:
`circuit_vs_kalman_max_abs` reports the largest difference, and the run fails
if it exceeds 1e-6. On 25 December 2026, with ngc-learn 3.2.4, all seven
example models that this route accepts ran, and the largest difference was
2e-13.

The synapses are fixed and nothing is learned, so the result says nothing about
learning in a neural circuit. To study that, use ngc-learn directly.

### ngc-learn: install and run

```bash
uv sync --frozen --python 3.14 --extra ngclearn
uv run --frozen --no-sync python src/gnn/main.py --only-steps "3,11,12" \
  --frameworks ngclearn --target-dir input/gnn_files/continuous \
  --output-dir output/ngclearn_check
```

That folder also holds models that this route refuses, so the run can finish with
warnings. Without the extra, Step 12 marks the programs as skipped and prints the
install command.

### ngc-learn: model contract

- **Accepted** · A single linear-Gaussian block, with optional control toward a goal
- **Refused** · Discrete models, separate Gaussian factors, several agents and files
  that mix discrete and continuous parameters

The program writes `simulation_results.json` to `NGCLEARN_OUTPUT_DIR`. `beliefs`
comes from the circuit and `kalman_filter_means` from the reference filter, whose
code the [JAX](jax.md) backend shares. The covariance is not independent
confirmation of the JAX result.

### ngc-learn: source

| Stage | Module |
|---|---|
| Rendering | [src/gnn/render/ngclearn/](../../../src/gnn/render/ngclearn/README.md) |
| Execution | [src/gnn/execute/ngclearn/](../../../src/gnn/execute/ngclearn/README.md) |

## Related integration (not a render backend)

- **[CatColab](catcolab.md)**: The manual handoff maps GNN's generic Step 7 JSON to CatColab Schema, Stock-and-Flow or Olog structures.

## Navigation

- [← Back to GNN Main Index](../README.md)
- [← Back to Master START_HERE](../../START_HERE.md)

---
*GNN: A text-based language for Active Inference generative models.*
