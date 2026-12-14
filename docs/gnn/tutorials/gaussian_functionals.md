# Three free-energy questions about one Gaussian sensor

> **Prerequisites.** Use Python 3.12–3.14, `uv` and a clone of this repository.
> Run `uv sync --frozen` at its root. The calculation uses natural logarithms.
> Every second parameter of a normal distribution below is a **variance**.

Suppose a sensor just read $-1$, but the preferred reading is near $2$.
Should the estimate move left or right? The answer depends on whether we
are explaining a measurement, evaluating a forecast or optimizing a
candidate belief about the future.

[Stochastic continuous dynamics](../../../input/gnn_files/continuous/stochastic_dynamics.md)
has two readouts of position and no action. Take just one epoch and one
readout. We will choose simple numbers to check by hand. This scalar
example uses the observation mechanism of that model. It does not fit a
trajectory or copy the example file's parameter values.

[Download the interactive example](gaussian_functionals.html) with GitHub's
**Download raw file** button and open it locally. Move the reading while
holding the preferred outcome fixed, then reverse those roles. The
simulation runs offline. Print it for a two-page record of your settings.

## Specify the forecast, sensor and preference separately

Write the state forecast as $r=N(m,P)$, the observation law as
$Y=aX+\epsilon$ with independent $\epsilon\sim N(0,R)$, and the **preferred
outcome law** as $c=N(d,V)$. Require $P,R,V>0$. Write $A$ for the channel
and $bA$ for its output law when the state has distribution $b$.
Then $rA=N(am,U)$ with $U=a^2P+R$.

| Question | Input held fixed | Quantity to report |
| --- | --- | --- |
| How well does a belief explain this observation? | Recorded $y$, forecast and sensor | Variational free energy (VFE) of a candidate posterior |
| How desirable and informative is this forecast? | Forecast under a specified policy, sensor and preferences | Expected free energy (EFE) in the risk plus ambiguity convention |
| Which future belief minimizes the prospective term? | Forecast, sensor, preferences and the factorization $b(x)A(y\mid x)$ | One future contribution to generalized free energy (GFE) |

This last problem keeps one policy and one time fixed. A full trajectory
objective can also include past observations, constraints across time and
a divergence over policies. GNN's filter computes the first posterior.
The prospective terms below are additional analysis with declared
preferences. A passive model alone supplies no ranking of actions.

## Condition on a reading

The conditional state law given $y$ is $q_y=N(m+aP(y-am)/U,PR/U)$.
For a candidate $b$, Bayes' rule gives

$$
F_y(b)=D(b\Vert q_y)-\log p(y), \qquad
-\log p(y)=\tfrac12\left[\log(2\pi U)+(y-am)^2/U\right].
$$

Here $D$ denotes KL divergence. The minimum occurs at $q_y$. Changing
the preferred outcome while keeping the joint observation law fixed
leaves this answer unchanged.

## Score the predictive law before observing an outcome

The conditional entropy of this sensor is $h_\epsilon=\tfrac12\log(2\pi e R)$.
One convention for a forecast's expected free energy is

$$
G(r)=D(rA\Vert c)+h_\epsilon.
$$

Equivalently, average the negative log preference density under the
forecast and subtract the mutual information $\tfrac12\log(U/R)$.
The two expressions agree because $I(X;Y)=h(Y)-h(Y\mid X)$.
Substituting a measured $y$ for this average changes the question.

## Optimize a future belief and certify its error

Allow the future state law to vary. In the stated factorization consider

$$
J(b)=D(b\Vert r)+D(bA\Vert c)+h_\epsilon.
$$

At $b=r$ the state divergence vanishes and $J(r)=G(r)$. For a
Gaussian candidate $N(u,s)$, its output law is $N(au,a^2s+R)$.
Integrate the Gaussian log density ratio using
$\mathbb E[(X-m)^2]=s+(u-m)^2$ to obtain

$$
D(N(u,s)\Vert N(m,P))=\tfrac12
\left[\log(P/s)+(s+(u-m)^2)/P-1\right].
$$

Set $k=1/P+a^2/V$. Differentiating in $u$ and $s$ gives

$$
u_*=\frac{m/P+ad/V}{k},\qquad
k=\frac1{s_*}+\frac{a^2}{a^2s_*+R}.
$$

The right side of the variance equation decreases continuously from
infinity to zero, so there is exactly one positive root. For $a=0$ this
returns $u_*=m$ and $s_*=P$. For $a\ne0$, multiply by $s_*(a^2s_*+R)$
to get a quadratic with one positive root.

**Why allow non-Gaussian beliefs?** A stationary point within the Gaussian
family alone would say little about the larger problem. In fact, for
$b_*=N(u_*,s_*)$ and every candidate with finite second moment and finite
divergences, the following identity holds.

$$
J(b)-J(b_*)=D(b\Vert b_*)+D(bA\Vert b_*A).
$$

To verify it, subtract the two divergences on the right. The remainder is
the difference between expectations under $b$ and $b_*$ of

$$
L(x)=\log\frac{b_*(x)}{r(x)}+
\mathbb E_{Y\mid x}\log\frac{(b_*A)(Y)}{c(Y)}.
$$

This is a quadratic in $x$. Its quadratic coefficient is
$(k-1/s_*-a^2/(a^2s_*+R))/2$. Its linear coefficient is
$u_*(1/s_*+a^2/(a^2s_*+R))-m/P-ad/V$.
Both vanish by the two stationarity equations. The expectations of a
constant cancel. Nonnegativity of KL now proves optimality, and the
first divergence forces uniqueness up to equality of laws.

## Reproduce three answers in one run

Set $m=0$, $P=R=V=a=1$, $y=-1$ and $d=2$. From the repository root run

```bash
uv run --frozen python - <<'PY'
from math import isclose, log, pi, sqrt
from gnn.analysis.linear_diffusion import LinearDiffusion

def divergence(m, p, n, v):
    return (log(v/p) + (p + (m-n)**2)/v - 1)/2

# One epoch. The process contributes no extra uncertainty at the first reading.
sensor = LinearDiffusion([[0]], [[0]], [[1]], [[1]], [0], [[1]])
obs = sensor.infer([0], [[-1]])
assert isclose(obs.filtered_mean[0, 0], -0.5)
assert isclose(obs.filtered_cov[0, 0, 0], 0.5)
assert isclose(-obs.log_evidence, log(4*pi)/2 + 0.25)

def future(u, s):
    return divergence(u, s, 0, 1) + divergence(u, s+1, 2, 1) + log(2*pi)/2 + 0.5

s_star = 1/sqrt(2)
gap = future(0, 1) - future(1, s_star)
assert isclose(gap, divergence(0, 1, 1, s_star) + divergence(0, 2, 1, s_star+1))
print(f"{-obs.log_evidence:.6f} {future(0, 1):.6f} {future(1, s_star):.6f}")
PY
```

Expected output, in nats relative to the chosen coordinates, is

```text
1.515512 3.572365 2.531932
```

The observed posterior has mean $-1/2$ and variance $1/2$. The predictive
mean stays at zero. The optimized future law has mean $1$ and variance
$1/\sqrt{2}$. The last two numbers differ by the certified cost of
keeping the forecast. The first number answers a separate inference
question and should be compared only within its observed-data problem.

## Check what changes with the units

Replace $Y$ by $\lambda Y$ for $\lambda>0$. Multiply $a,d,y$ by
$\lambda$ and $R,V$ by $\lambda^2$. The state posterior and the future
optimizer are unchanged. The output KL terms and the optimality gap
are also unchanged. The negative log observation density and the sensor
entropy each shift by $\log\lambda$, so every displayed score shifts
by that amount. A continuous score can be negative. Report the units,
base measure and sign whenever comparing scores.

## Sources and scope

- [Särkkä, *Bayesian Filtering and Smoothing*, theorem 4.2](https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf#page=77) develops the linear Gaussian measurement update.
- [Parr and Friston, *Generalised free energy and active inference*, equations 19–20](https://doi.org/10.1007/s00422-019-00805-w) motivate the distinction between prospective objectives and observed inference.
- [Duchi, *Lecture Notes on Statistics and Information Theory*, sections 2.1 and 2.2](https://web.stanford.edu/class/ee377/lecture-notes.pdf#page=21) gives KL identities and the role of Gaussian moments. The scalar optimizer and error identity above are derived here for the specified factorization.

## Next steps

The [coupled trajectory example](../../../examples/gaussian_paths/README.md) extends this calculation to correlated paths, rectangular sensors and multiple agents. It uses singular vectors to solve the covariance equation and derives an error bound for non-Gaussian competitors.

Change $d$ in the preference term, recompute $u_*$ and check that the
observed posterior is unchanged. Then compare [irregular observations
in a state-space model](../state_space_models.md), the
[continuous examples](gnn_examples_doc.md), [JAX action-score counterexample](../implementations/jax.md#expected-free-energy-mechanics) and the
[finite-channel descent argument](https://github.com/ActiveInferenceInstitute/fep_formal/blob/aa6a797d74caf2bce20afaf3df81b0c70f3920c1/specs/mathematical-foundations/channel-descent.md).
