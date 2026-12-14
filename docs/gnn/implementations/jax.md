# JAX filtering, prediction and action scores

> Documentation version 2.0.0 · Python / JAX

## Overview

An observation can change a belief without any decision being made.
Identify the model family before interpreting a trace. In particular,
the field named `expected_free_energy` in the generic categorical program
has its own computational convention. Two models can have identical
filters yet select opposite actions.

## Architecture and input parameters

[Step 11 dispatch](../../../src/gnn/render/jax/jax_renderer.py) selects
a program from the declared model and execution contract. Check
[backend admission](README.md) first.

| Model | State update | What can be compared |
| --- | --- | --- |
| Static categorical | Update the current belief with each reading | Posterior masses, observing the same data in the same order |
| Passive categorical dynamics | Condition, then apply transition slice zero | Filtered and next predicted masses |
| Generic categorical decision model | Condition, score each action and propagate the selected transition | Each action score, its convention and its minimizing index |
| Linear Gaussian | Propagate means and covariances and condition on measurements | Innovations, posterior means and posterior covariances |

Factorized, multi-agent and dedicated POMDP entry points have their own
contracts. The following score calculation refers specifically to the
[generic categorical generator](../../../src/gnn/render/jax/jax_model_generator.py).
The name of the compute backend alone cannot identify an objective.

### Read one categorical step in causal order

Columns of $A$ index hidden states and rows index observations.
$B_{iju}$ is the chance of arriving at state $i$ from state $j$ under
action $u$. $D$ is the initial state law. $C$ contains outcome payoffs.
The initial true state and the agent's initial belief are different
objects even when they share the same prior.

1. Draw a reading from the column of $A$ selected by the true state.
2. Multiply the agent's incoming belief by the likelihood row for that
   reading. Normalize to obtain the filtered belief $q$. A zero total
   mass means this update is undefined.
3. With decisions enabled, compute $r_u=B_u q$ and $p_u=A r_u$ for
   each action. Choose the index of the smallest score.
4. Propagate the environment from its sampled state and the agent from
   its filtered distribution. The stored belief describes the instant
   **before** this transition. A static model keeps the updated belief.
   A passive dynamical model advances without choosing an action.

<a id="expected-free-energy-mechanics"></a>

## Which score does the generated program minimize?

The generated function `compute_expected_free_energy` uses the following
heuristic, written here without its numerical safeguards.

$$
S(u)=H(p_u)-p_u^\top C+0.1\,D_{\rm KL}(r_u\Vert D).
$$

The first term is **positive predictive entropy**. Information gain
would subtract the mean conditional entropy. The second term uses a
linear payoff. The last term compares predicted state masses with the
initial state law. The implementation adds $10^{-8}$ inside logarithms
and omits state terms at or below that threshold. These details matter
near a zero. A finite score from the regularized calculation cannot
establish finite mathematical KL for disjoint supports.

For comparison, one expected free energy convention uses a normalized
preference law $c$ and the observation channel.

$$
G(u)=D_{\rm KL}(p_u\Vert c)+\sum_s r_u(s)H(A_{\cdot s}).
$$

Taking $c=\mathrm{softmax}(C)$ is an explicit modelling choice.
It yields $G(u)=-p_u^\top C+\log\sum_o e^{C_o}-I_{r_u}(X;Y)$.
The sign of predictive entropy differs between this expression and
the generated heuristic. The two scores can rank actions differently.

### A two-action check by hand

Let $A$ be the identity, $C=(0,0)$ and $D=(1/2,1/2)$.
Give every column of $B_0$ the law $(0.9,0.1)$ and every column
of $B_1$ the law $(0.5,0.5)$. Both forecasts are independent of the
filtered state. In this example the observation entropy given the state
is zero and the preference law is uniform.

| Action | Predictive entropy | State KL to D | Generated score S | Risk plus ambiguity G |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.325083 | 0.368064 | **0.361889** | 0.368064 |
| 1 | 0.693147 | 0 | 0.693147 | **0** |

Entries are rounded to six decimals. Under minimization the generated
rule selects action 0 and the comparison objective selects action 1.
A change of objective would change behavior, even with the same random
seed. Keep the per-action vector, the selected index and the formula
together when comparing implementations.

### How to check a generated program

After importing `compute_expected_free_energy` and `choose_action` from
a generated two-state, two-observation, two-action program, run this
calculation in that program's environment. The transition slices are
stacked along the last axis.

```python
import jax.numpy as jnp
import numpy as np

params = {
    "A_matrix": jnp.eye(2),
    "B_matrix": jnp.stack(
        [jnp.array([[0.9, 0.9], [0.1, 0.1]]), jnp.full((2, 2), 0.5)],
        axis=-1,
    ),
    "C_vector": jnp.zeros(2),
    "D_vector": jnp.full(2, 0.5),
}
choice, scores = choose_action(params, params["D_vector"])
np.testing.assert_allclose(scores, [0.361889, 0.693147], atol=1e-6, rtol=0)
assert int(choice) == 0
```

The observation likelihood and prior determine an observed posterior.
The calculation above ranks predicted outcomes. A prospective
contribution to generalized free energy additionally specifies which
future beliefs can vary. See [three Gaussian questions](../tutorials/gaussian_functionals.md)
for an example where all three calculations have different answers.

## Continuous (linear-Gaussian) models

When `is_continuous_spec` (`src/gnn/render/continuous_common.py`) recognises a
continuous specification (`F`/`H`/`Q`/`R`, `prior_mean`/`prior_cov`, optional
`u`, `goal_mean`, `control_gain`), `render_gnn_to_jax` delegates to the shared
generator `src/gnn/render/continuous_script.py` instead of the POMDP template. The
emitted script runs an online Kalman filter (Joseph-form covariance update) and,
when `goal_mean`/`control_gain` are present, closes the control loop with
`u_t = control_gain · (goal_mean − μ_t)`. Results follow the continuous schema:
`beliefs` (posterior means), `posterior_cov`, `true_states_continuous`,
`observations_continuous`, `controls`, and `rmse_vs_true`. The exemplars under
`input/gnn_files/continuous/` exercise this path.

### Two coupled Gaussian agents

Set `agent_coupling: gnn_joint_gaussian_filter_v1` and `nr_agents: 2` in
ModelParameters. InitialParameterization declares two ordered agent IDs and
their state, observation, and control axis labels. The resulting offsets
specify the rows and columns of the full joint F, H, Q, R, prior covariance,
and control matrix. Supply every cross-agent entry explicitly, including
zeros. Q, R, and the prior covariance are symmetric positive definite.

The prior describes the first observed state. Inference at time t uses
observations through t. Each fixed control at t contributes
`control_matrix @ control_sequence[t]` to the state at t+1. Supply one
observation per timestep and one control per transition. Process and
observation noise are independent across times and series. Their joint
covariances allow correlation between agents within each series.

The JAX runner records full posterior means, covariances, cross-agent
covariance blocks, per-agent views, and the ordered axis identities. Joint
state, observation, and control dimensions can each be at most 16. The
contract allows at most 128 observations. The output uses the
`gnn_joint_gaussian_filter_v1` schema. Before filtering, the generated script
checks that its embedded inputs still match `source_spec_sha256`. To change
observations or controls, edit the GNN source and render again.
The independently declared agent contract remains available for separate
models. [RxInfer](rxinfer.md#two-coupled-gaussian-agents) supports the same joint
filtering contract. Other targets return an unsupported outcome. Read the
[coupled Gaussian source](../../../input/gnn_files/continuous/joint_gaussian_agents.md).

## Read the generic categorical trace

The generated simulation writes JSON through `save_simulation_results`.
Use the nested fields below when comparing runs of this generator.

| Field | Meaning |
| --- | --- |
| `simulation_trace.observations` | One sampled observation index per epoch |
| `simulation_trace.beliefs` | Posterior masses with shape time by state |
| `simulation_trace.actions` | Selected action indices, empty in inference-only runs |
| `simulation_trace.efe_history` | One score per time and action, empty in inference-only runs |
| `metrics.expected_free_energy_convention` | Formula for the scored trace, null in inference-only runs |
| `metrics.average_efe` | Mean over **all** scored entries, null in inference-only runs |
| `simulation_trace.belief_confidence` | Maximum posterior mass at each time |

To report the mean **selected** score, first check that the run has
actions. For a trace loaded as `trace = data["simulation_trace"]`, use

```python
import numpy as np

actions = np.asarray(trace["actions"], dtype=int)
values = np.asarray(trace["efe_history"])
if not len(actions):
    raise ValueError("No action scores in this trace")
if values.ndim != 2 or values.shape[0] != len(actions):
    raise ValueError("Expected one row of scores per action decision")
if np.any(actions < 0) or np.any(actions >= values.shape[1]):
    raise ValueError("Action index out of range")
selected = values[np.arange(len(actions)), actions]
print(selected.mean())
```

A matching seed across libraries does not imply the same observations
or trajectories. For a filter comparison, replay identical observations,
priors, transition slices and action indices. Then compare each normalized
posterior and the corresponding prediction before comparing objectives.

## Source references and further reading

- [Generic categorical simulation and serialization](../../../src/gnn/render/jax/jax_model_generator.py)
- [JAX dispatch and supported entry points](../../../src/gnn/render/jax/jax_renderer.py)
- [Continuous script generation](../../../src/gnn/render/continuous_script.py)
- [Step 12 execution and device selection](../../../src/gnn/execute/jax/jax_runner.py)
- [Framework integration](../integration/framework_integration_guide.md)
- [State-space model selection](../state_space_models.md)
- [Implementations index](README.md)
