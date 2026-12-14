# Choosing a state-space model in GNN

Begin with what you expect to observe. Can only one outcome occur at a time, or can several instruments return simultaneous readings? Will the observer set an input, choose among actions, or only watch? These questions narrow the choice of model and the evidence needed to check it.

## Start from a working specification

| Scientific question | Example to inspect | First check |
|---|---|---|
| What can a single reading tell us? | [Binary perception](../../input/gnn_files/basics/static_perception.md) | Weight a likelihood row by the prior and divide by its sum. |
| How does an unseen finite state evolve? | [Hidden Markov model](../../input/gnn_files/discrete/hmm_baseline.md) | Fix the action slice and check the update against a short enumerated path. |
| Can motion explain an apparent sensor offset? | [Oscillator with drifting bias](../../input/gnn_files/continuous/damped_oscillator_bias.md) | Compare what the first and second readings can distinguish. |
| Does the same observation law imply the same forecast? | [Continuous signal with a switching link](advanced/clocked_detector.md) | Recover each forecast from the [finite likelihood](advanced/clocked_projection.md) at the specified times. |
| What happens when an estimate drives the next input? | [Continuous navigation](../../input/gnn_files/continuous/continuous_navigation.md) | Confirm when the controller sees the observation and which posterior it uses. |
| How do preferences change a choice? | [Discrete planning](../../input/gnn_files/discrete/actinf_pomdp_agent.md) | Hold dynamics fixed and vary the preference distribution. |
| Which variables couple multiple agents? | [Stigmergic swarm](../../input/gnn_files/multiagent/stigmergic_swarm.md) | Identify the shared environment and the per-agent declarations. |

The [language reference](gnn_syntax.md) describes the notation. The [model-kind implementation](../../src/gnn/render/pomdp_contract.py) and [backend registry](../../src/gnn/render/framework_registry.py) show which declarations a renderer can recognise. A complete model can be outside a particular renderer's supported family.

## Read a model in four passes

1. In `StateSpaceBlock`, distinguish a variable's range from its storage dimensions. A column of probabilities over two states and a two-coordinate vector in real space carry different constraints.
2. Trace `Connections` and `Time` together. Mark the initial instant, the first reading and the input that affects each transition. A continuous variable can be sampled at discrete times.
3. In `InitialParameterization`, inspect axes and units. For `A[outcome,state]`, sum down each column. For `B[next,previous,action]`, hold the final two indices fixed. For a linear observation `H`, perturb one coordinate and read the corresponding column. Its entries are gains. Check symmetry and the appropriate definiteness conditions on noise covariances separately.
4. Choose a question. Prediction uses past data, filtering includes the current reading and smoothing includes later readings. Control adds a choice and an objective. A controller that acts on a posterior mean and a policy that minimises expected free energy can use the same observations while selecting different inputs.

## Try the oscillator calculation

The first reading combines position and bias. The second combines velocity and half the bias. Shift the three coordinates by $d=(-1,-1/2,1)^\top$. The readings initially agree because $Hd=0$. After a transition the difference is $HFd=(-0.10,0.07)^\top$. If the state stayed frozen, taking more samples would reduce noise while leaving the same ambiguity.

From a [configured checkout](../SETUP.md), run this example at the repository root. It reads both source files through the parser. The chosen oscillator measurement is illustrative.

```bash
uv run --frozen --no-sync python - <<'PY'
import numpy as np
from gnn.manuscript.atlas import BinaryChannel, Oscillator, SOURCE, OSCILLATOR

sensor = BinaryChannel.read(SOURCE)
print(sensor.posterior(0))  # (9/11, 2/11) to floating-point precision

model = Oscillator.read(OSCILLATOR)
print(model.responses()[:2])
mean, covariance = model.condition(np.array([1., -.5]))
print(mean)
print(covariance)
PY
```

The [independent tests](../../tests/main/test_manuscript_atlas.py) check the Gaussian result by solving for a precision matrix. If you change the initial law, examine the effect before changing a backend. Adding process noise before the first observation would change this calculation.

## Change the observation schedule

If the time between readings varies, specify how the process evolves during the gap. The [irregular sampling guide](advanced/irregular_sampling.md) derives a two-coordinate example from a continuous generator. Use the [sensor experiment](advanced/irregular_sampling.html) to compare a prediction with the smoothed estimate at a missing observation. Reverse the last reading and check which quantities change.

When a working instrument sends only alarms, silence can change the state estimate. Use the [threshold observation guide](advanced/threshold_observations.md) to model a failed channel, derive the resulting non-Gaussian update and compare plans when repeated measurements share noise.

## Separate three uses of free energy

| Quantity | Question | Information to record |
|---|---|---|
| Variational free energy | Which candidate belief best accounts for an observed datum? | Joint model, realised data, variational family and support |
| Expected free energy | How does a policy score under its predictive law? | Policy, horizon, preferences, sign, information terms and precision |
| Generalized free energy | How do candidate beliefs about observed and future variables enter a joint objective? | Future factors, prior, variational dependencies, policy weights and observed terms |

The [mathematical chapter](../manuscript/02_system_context.md) gives an explicit condition under which one future contribution agrees with a particular expected free energy convention. That agreement does not make the complete functionals equivalent.

## Decide what counts as agreement

Preserve the source revision, named axes, observation sequence, initial distribution, action schedule and inference target. Compare an intermediate quantity such as a predictive mass or innovation before comparing final beliefs. For sampled results, also record the inference algorithm, seed, number of draws and uncertainty. Where latent coordinates differ, either provide the transformation or compare distributions on shared observables. A rendering success establishes that an artifact was produced. The [reproduction guide](../manuscript/05_reproducibility.md) describes the further evidence for a run.

[Three free-energy questions about one Gaussian sensor](tutorials/gaussian_functionals.md)
works through all three rows with one channel. It shows why a reading of
$-1$ can move the posterior to the left while a preferred outcome of $2$
moves the optimal future belief to the right.

The [coupled Gaussian example](../../examples/gaussian_paths/README.md) keeps correlations between agents and times. It checks the observed evidence against a recursive filter and distinguishes the fixed forecast score from the minimum over future path beliefs.

Continue with the [illustrated derivations](../manuscript/S01_source_surface.md), [figure checks](../development/manuscript_atlas.md) and [research extensions](../manuscript/06_limitations_and_next_steps.md).
