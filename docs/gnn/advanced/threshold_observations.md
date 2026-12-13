# What does a silent instrument tell us?

A scheduled detector reports no alarm. A second instrument is available. Before deciding whether to use it, separate three questions. Was the first attempt informative? How much new evidence would another reading supply? Which action follows from a distribution over plans?

[Try the two experiments offline](threshold_observations.html) · [Choose a state-space model](../state_space_models.md) · [Analysis source](../../../src/gnn/analysis/threshold_sensor.py) · [Independent checks](../../../tests/analysis/test_threshold_sensor.py)

## When silence changes a forecast

The [irregular sampling calculation](irregular_sampling.md) omits an observation by an external schedule. The forecast remains intact. Here the schedule calls for a reading. The state $X$ has a Gaussian forecast with mean $m$ and standard deviation $s>0$. A detector measures $V=X+\epsilon$, with independent Gaussian noise of mean zero and standard deviation $r>0$. It transmits if $V>T$. The channel fails independently with probability $p$. The receiver knows the schedule but cannot tell a failed transmission from a measurement at or below threshold.

| Receiver's record | Likelihood given state $x$ | Meaning |
| --- | --- | --- |
| `unscheduled` | $1$ | No attempt was due. Condition on this fixed design. |
| `silent` | $p+(1-p)\Phi((T-x)/r)$ | A scheduled alarm did not arrive. |
| `alarm` | $(1-p)\Phi((x-T)/r)$ | A scheduled alarm arrived. |

Only the last two rows form a probability distribution over outcomes of a scheduled attempt. Here $\Phi$ and $\phi$ denote the standard normal distribution function and density.

Put $L=\sqrt{s^2+r^2}$ and $a=(T-m)/L$. The probability of silence is $Z=p+(1-p)\Phi(a)$. Given silence, the working channel has posterior mass $w=(1-p)\Phi(a)/Z$. The failed channel retains mass $1-w$ and the original state distribution. To derive the working component, condition the analogue value on $V\leq T$, then regress $X$ on $V$. The slope is $s^2/L^2$ and the regression residual is independent of $V$. With $\lambda=\phi(a)/\Phi(a)$ the mean shift and conditional variance are

$$
\delta=-s^2\lambda/L,\qquad v_-=s^2-(s^4/L^2)\lambda(\lambda+a).
$$

Mix the two components using total expectation and total variance.

$$
m'=m+w\delta,\qquad v'=wv_-+(1-w)s^2+w(1-w)\delta^2.
$$

Omitting the final term understates uncertainty when the two causes have different conditional means. An observed alarm identifies a working channel, so $p<1$ affects the evidence for the alarm but cancels from its posterior density.

For $m=T=0$ and $s=r=1$, write $k=(1-p)/(1+p)$. The silence probability is $(1+p)/2$, the new mean is $-k/\sqrt{\pi}$ and the variance is $1-k^2/\pi$. With loss probability $1/3$ the two causes have equal posterior probability. The mean is $-0.282095$ and the variance is $0.920423$. For $p=1$, silence is certain and the update vanishes. An alarm in that limit has no defined posterior.

**Scope.** These moments describe one scheduled event. The conditional density is generally non-Gaussian. Feeding the moments back as a Gaussian would be an approximation. Continuous monitoring until a threshold crossing would require a path law. Neither operation is built into this example.

## When it pays to change instruments

Start a separate experiment with a fresh standard normal state. The target is its sign. Delivery is perfect and the threshold is zero. Each instrument reports the sign of the state plus centred Gaussian noise. A and B have noise standard deviations $1/\sqrt{3}$ and $1$ respectively. The two errors are jointly Gaussian and independent of the state. On a repeat they have correlation $\rho\in[0,1]$. On a switch they are independent. Even on a switch the readings share the same continuous state. Knowing only its sign leaves uncertainty about its magnitude.

For a fixed pair with noise scales $u,v$ and noise correlation $c$, the sign error rates and the probability of disagreement satisfy

$$
e_u=\arctan(u)/\pi,\qquad e_v=\arctan(v)/\pi,\qquad
d=\arccos\!\left(\frac{1+cuv}{\sqrt{1+u^2}\sqrt{1+v^2}}\right)/\pi .
$$

One way to see this is to project a rotationally symmetric standard Gaussian onto two directions. The sectors where the signs disagree cover twice the angle between the directions. The angle is the inverse cosine of the standardized covariance. Apply this argument to each report and the state, then to the two reports together.

By simultaneous reflection all three rates hold conditional on a positive state. Write $a,b,c',f$ for the four probabilities of $(++,+-,-+,--)$ given $X>0$. Then $c'+f=e_u$, $b+f=e_v$ and $b+c'=d$. Solving these equations and normalizing gives

$$
R=\tfrac12(2-e_u-e_v-d,\ e_v-e_u+d,\ e_u-e_v+d,\ e_u+e_v-d).
$$

The negative-state row is its reverse $R^*$. The joint information gain in nats is $I=D_{\mathrm{KL}}(R\Vert (R+R^*)/2)$. Zero cells contribute zero. With a uniform preference over the four report pairs, the joint expected free energy for this sign target is $G=\ln4-I$. This calculation scores a prospective measurement. It does not fit the current posterior or evaluate a generalized free energy.

| Repeated noise correlation | AA gain | AB or BA gain | Best information |
| ---: | ---: | ---: | --- |
| 0 | 0.344286 | 0.290902 | Repeat A |
| 0.75 | 0.282063 | 0.290902 | Switch |
| 1 | 0.242586 | 0.290902 | Switch |

For AA let $q=1-d$ and $b_0=1-2e_u=2/3$. The two discordant cells have equal conditional probability under either sign and add no information. With binary entropy $h$ in nats, $I_{AA}=q[\ln 2-h((1-b_0/q)/2)]$. Differentiating with respect to $q$ gives $\tfrac12\ln(1-b_0^2/q^2)<0$. Agreement increases strictly with $\rho$. The AA and AB gains therefore cross exactly once. The tests bracket this point between 0.6528357019 and 0.6528357020. In contrast, adding the two single-report gains would always favor repeating A. At perfect repeat correlation the second reading is a copy and adds zero information.

## When the most probable sequence starts with the less likely action

Fix both actions before either report. Use the plan order AA, AB, BA, BB. Given prior plan masses $E$ and precision $\gamma$, normalize $E_\pi\exp(-\gamma G_\pi)$. Sum AA and AB to obtain the probability of starting with A. Summing BA and BB gives the probability of starting with B. At zero precision the prior is recovered. Zero prior masses remain zero.

Run from a development checkout after syncing the frozen environment.

```python
from math import exp, sqrt
from gnn.analysis.threshold_sensor import compare_sign_plans, threshold_update

event = threshold_update(0, 1, 1, 0, event="silent", loss=1 / 3)
print(exp(event.log_evidence), event.mean, event.variance)
result = compare_sign_plans(
    (1 / sqrt(3), 1),
    repeat_correlation=0.75,
    prior=(0.05, 0.40, 0.25, 0.30),
    precision=1,
)
for label, plan, mass in zip(("AA", "AB", "BA", "BB"), result.plans,
                             result.probabilities, strict=True):
    print(label, plan.information, plan.single_sum, plan.cost, mass)
print(result.first_action)
```

The modal plan is AB with probability 0.415551. The probability of starting with B is 0.532962. The prior breaks the information tie between AB and BA. A controller selecting the modal plan, a controller selecting the marginal mode and one sampling from the posterior implement distinct decisions. Choosing the second instrument after seeing the first report would require a contingent policy.

## Verify what a finite representation preserves

The native GNN models for [AA](sign_aa.md), [AB](sign_ab.md), [BA](sign_ba.md) and [BB](sign_bb.md) encode the experiment at $\rho=0.75$. The letters name instruments. Within each file `A` denotes a likelihood and `B` denotes a transition. The state is a sign and the observation is a **pair** of reports. Each likelihood column represents the entire joint distribution of the pair for one sign. Treating the reports as independent given the sign would lose their dependence through the magnitude of the state and, for repeats, through shared noise.

The fixed action in each file leaves the sign unchanged. Plan selection happens outside these four observation models. Extract one file directly and check the declared probabilities.

```sh
uv run --frozen --no-sync python -m gnn.extract \
    docs/gnn/advanced/sign_ab.md --strict --strict-probabilities
```

These finite models recover sign posteriors, joint information and the expected free energy for a uniform preference. They discard the continuous magnitude. The [projection tests](../../../tests/analysis/test_sign_projection.py) verify seven ontology identifiers, matrix provenance, both conditional columns and two independent evaluations of the objective. They compute the gain from the posterior over signs, then compute risk plus ambiguity directly from the outcome marginal and the conditional likelihood. With uniform preference $U$ and the joint report $Y$, the identity is

$$
D_{\mathrm{KL}}(P(Y)\Vert U)+H(Y\mid S)=\ln4-I(S;Y).
$$

## Verify the calculations

```sh
uv run --frozen --no-sync python -m pytest tests/analysis/test_threshold_sensor.py \
    tests/analysis/test_sign_projection.py -q
```

The tests integrate the continuous likelihood against the prior and use two-dimensional quadrature to check the joint sign cells. They include a rare-event calculation, total variance across reports, impossible alarms and perfectly shared errors. The Python API takes explicit parameters. This exercise leaves the GNN syntax, masks, generated executors and model corpus unchanged.

## Sources and further reading

- [Tallis (1961)](https://doi.org/10.1111/j.2517-6161.1961.tb00408.x) develops truncated Gaussian moments. [Lee (1992)](https://www.ism.ac.jp/editsec/aism/pdf/044_1_0107.pdf) studies the Laplace continued fraction used in the rare tail.
- [Han and colleagues (2015)](https://doi.org/10.1109/TAC.2015.2406975) show how choosing a stochastic transmission schedule affects Gaussian closure.
- [Goemans and Williamson (1995)](https://doi.org/10.1145/227683.227684) use the geometric sign-disagreement identity for randomized hyperplane rounding.

[Advanced guides](README.md) · [GNN documentation](../README.md)
