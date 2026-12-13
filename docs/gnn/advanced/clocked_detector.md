# When two reports agree but the forecasts differ

An instrument sends an alarm, then says nothing. At the next poll, how likely is another alarm? A model can assign exactly the right probability to every possible pair of reports and still answer this question incorrectly. The missing information is the magnitude of the signal between observations.

[Inspect the finite GNN model](clocked_projection.md) · [Read the forecast implementation](../../../src/gnn/analysis/clocked_detector.py) · [Check the independent calculation](../../../tests/analysis/test_clocked_detector.py)

## Set the clock and the reporting protocol

Choose three strictly increasing times. Record events at the first two and make a prediction at the third. Both the signal and the link evolve across every gap. For a positive rate $\lambda$, the stationary signal satisfies

$$
dX_t=-\lambda X_t\,dt+\sqrt{2\lambda}\,dW_t,\qquad X_0\sim N(0,1).
$$

Over a gap $h$, multiply the old signal by $r=\exp(-\lambda h)$ and add independent Gaussian noise of variance $1-r^2$. The link is an independent stationary binary Markov chain. Its probability of being up is $a$. Over a gap $h$, keep its current state with probability $\exp(-\kappa h)$ and otherwise redraw from stationarity. This transition has the semigroup property. The sign of the continuous signal generally does not.

| Record | What is known | Event entering the calculation |
|---|---|---|
| `idle` | No poll was scheduled | Whole sample space |
| `erased` | A poll occurred and its record was independently masked | Whole sample space conditional on that mask |
| `outage` | Diagnostics confirmed a failed link | Link down |
| `alarm` | A scheduled instrument transmitted | Link up and signal positive |
| `silence` | No transmission, no diagnostic information | Link down or signal nonpositive |

The records describe different protocols. Only alarm and silence form the binary partition used in the [finite model](clocked_projection.md). Do not add the probability of outage to that of silence. An outage already contributes to silence. An idle slot and independent erasure have the same posterior here because polling leaves both processes undisturbed. A state-dependent mask would require its own likelihood.

## Compute a forecast two ways

Both correlation half-lives are one time unit. The link is up two thirds of the time. In a [configured checkout](../../SETUP.md), run the following from the repository root.

```python
from math import log
from gnn.analysis.clocked_detector import ClockedDetector

device = ClockedDetector(signal_rate=log(2), link_rate=log(2), availability=2/3)
times = (0, 1, 3)
for law in ("exact", "sign_chain"):
    result = device.forecast(times, ("alarm", "silence"), law=law)
    print(law, result.evidence, result.alarm)
```

For each history, the probability of that history is identical in both calculations. The last two columns give the probability of a transmitted alarm at time three, conditional on the history.

| At zero | At one | History probability | Exact | Sign chain |
|---|---|---:|---:|---:|
| Alarm | Alarm | 5/27 | 0.442682 | 0.435323 |
| Alarm | Silence | 4/27 | 0.307102 | 0.295450 |
| Silence | Alarm | 4/27 | 0.426124 | 0.435323 |
| Silence | Silence | 14/27 | 0.275263 | 0.278592 |

If the second report is an alarm, both the sign and the link are known then. The sign chain forgets the first report. The exact calculation still uses it to learn about the hidden magnitude. If the second report is silence, the explanation could involve the link or the signal. In general, multiplying the posterior probability of a positive signal by the posterior probability of an available link gives the wrong alarm probability. The `alarm` field returns their joint probability.

## Locate the loss of memory

Write $S_i=\operatorname{sign}(X_{t_i})$ and let $c_{ij}=2\arcsin(\exp(-\lambda|t_i-t_j|))/\pi$. Reflection symmetry cancels odd moments. Expanding the product of the three indicators $(1+s_i S_i)/2$ yields

$$
P(S=s)=\frac{1+c_{01}s_0s_1+c_{12}s_1s_2+c_{02}s_0s_2}{8}.
$$

A first-order sign chain fits both adjacent pair laws. It replaces $c_{02}$ by $c_{01}c_{12}$. To see why the difference $\Delta=c_{02}-c_{01}c_{12}$ is strictly positive, condition on the middle signal. Given $X_{t_1}$ the two endpoints are independent. Given only its sign, the conditional expectations of both endpoint signs still increase strictly with $X_{t_1}$. Their covariance is positive. Indeed for two increasing functions $f,g$ of a nondegenerate random variable $Z$, twice their covariance is the expectation of $(f(Z)-f(Z'))(g(Z)-g(Z'))$ for an independent copy $Z'$. Here the functions are strictly increasing and the middle signal given its sign is continuous.

Each sign path changes by $\Delta s_0s_2/8$. If the initial link is down, summing over $s_0$ cancels that change. If it is up, the first report fixes $s_0$ and the visible target contains $s_2$, so contributions within each output cell have the same sign. Therefore the total variation distance between the two joint laws of the report pair, future sign and future link is exactly $a\Delta/2$. In the example this is about 0.008722. Dropping the future variables reduces the distance to zero.

## Inspect the finite projection and its limits

The hidden coordinate in `clocked_projection.md` is the **future** sign and link. The likelihood conditions the earlier reports on this category. This is a factorization of a joint probability table for a fixed clock. The identity transition serves a single query. Changing a time requires recomputing the likelihood. Iterating the identity would assert an entirely different process.

The private `X-GNN-ClockedDetector` section carries the reference times and parameters. The Markdown parser retains this block as text. The example reads it explicitly to check the numbers. A transport test adds free-form `BoundaryAnnotation` prose, then checks the clock, prose, variables, connections, numerical parameters, equations and ontology terms on both serializer paths. Some formats normalize whitespace, omit raw sections or represent an absent description by an empty string. The checks make no claim of byte identity, general semantic digest identity or native execution of the continuous dynamics.

Run `uv run --frozen --no-sync python -m pytest tests/analysis/test_clocked_detector.py -q`. Independent quadrature integrates over the middle value and uses conditional Gaussian probabilities for both endpoints. Compare with [masking a diffusion measurement](irregular_sampling.md) and [a single detector with independent losses](threshold_observations.md).

[Särkkä and Solin](https://doi.org/10.1017/9781108186735) develop linear stochastic differential equations. The [Gaussian hyperplane identity](https://doi.org/10.1145/227683.227684) gives the sign correlation. The finite query and the total variation calculation above follow from these ingredients under the stated clock and link assumptions.

## Does the forecast change which sensor to use?

Suppose we want to learn the sign at the forecast time. The ordinary link only transmits a positive sign when it works. An alternative bypass transmits the sign reliably. Take the log prior odds of bypass versus link to be $-c$ and fix policy precision at one.

An alarm from the ordinary link leaves no doubt about the sign. After silence, a positive signal with an unavailable link has mass $b$ and a negative signal has mass $n$. The information gained by using the bypass is the probability of silence times the entropy remaining after silence. Weighting alarms by $e^\beta$ relative to silence adds $\beta b$ to the bypass advantage. This term describes a preference over **reports**. A preference over the unchanged signal would cancel between policies.

```python
import math
from gnn.analysis.clocked_detector import ClockedDetector, compare_sign_readouts

detector = ClockedDetector(math.log(2), math.log(2), 2 / 3)
for law in ("exact", "sign_chain"):
    forecast = detector.forecast((0, 1, 3), ("alarm", "silence"), law=law)
    decision = compare_sign_readouts(forecast, cost=0.5)
    print(law, decision.threshold, decision.log_odds(math.log(2)))
```

![At twice the weight for alarms, the continuous signal favors bypass and the sign chain favors the ordinary link.](../../../output/figures/gnn_atlas_readout.png)

Both models give the first two reports the same probability. Their rankings reverse because the forecast depends on more than the last sign. At zero missed-positive mass the readouts agree, and `threshold` returns `None` because there is no unique crossing.

The [independent tests](../../../tests/analysis/test_sign_readout.py) build a separate sign-by-report table for each policy. They compare the resulting mutual information and normalized log preferences with the formula used by the [figure generator](../../../scripts/manuscript_fig_sign_readout.py). The finite projection's `C` vector concerns the **earlier pair** and stays uniform. Neither the future reporting channel nor its preference is inferred from that vector.
