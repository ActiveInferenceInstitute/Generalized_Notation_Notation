# When the most probable plan starts with the less probable action

A sensor reports west and weather signal **c**. The agent can stay or
switch, then choose again. For a range of policy precisions,
the most probable two-step plan can be **switch, switch** even though
the total probability of **stay** on the first step exceeds one half.
Both answers come from the same distribution over plans.

This calculation uses the [factored fixture](../../../tests/export/factored_example.json)
that GNN exports to GEO_INFER. The [replay](policy_marginals.py) reads that file
directly, checks its source digest and uses only Python’s standard library.

```bash
python3 docs/other/geo_infer/policy_marginals.py
```

## Which state and observation laws are being compared?

The hidden state is a pair consisting of a location and a phase.
Location can be west or east. Phase takes three values and advances
cyclically. The movement action preserves or exchanges the locations.
The position sensor depends on location. The weather sensor depends on
phase and location, in that order. Conditional independence gives a
product of the two likelihoods at each time.

Read the rounded ninths in the likelihood table as rational numbers.
Then the six joint prior masses give evidence $109/600$ for observation
indices $(0,2)$. Using the literal decimals lowers that sum by about
$6.17 \times 10^{-18}$ before floating-point rounding.
The observed variational free
energy **at the exact posterior** is therefore $-\log(109/600)$, about
1.705582 nats. This number is fixed before comparing any plans.

## How much information does the second observation add?

Write $q$ for the current posterior, $X$ for the initial hidden state
and $Y_1,Y_2$ for the two future observation pairs. A plan $\pi$ fixes
both movements in advance. Given $X$ and $\pi$, both hidden states
are deterministic and the two future reports are independent. Write
$L_\pi(y,z\mid x)$ for the product of their conditional probabilities
and $m_\pi(y,z)=\sum_x q(x)L_\pi(y,z\mid x)$. The replay enumerates
six possible starting states and $8^2$ possible report sequences per plan.

Let $u$ add the supplied log preference scores across modalities.
The cost convention for this example is

$$
G_\pi=-\mathbb{E}_\pi[u(Y_1)+u(Y_2)]
-\sum_{x,y,z}q(x)L_\pi(y,z\mid x)
 \log\frac{L_\pi(y,z\mid x)}{m_\pi(y,z)}.
$$

The last sum is $I_\pi(X;Y_1,Y_2)$. The chain rule gives
$I_\pi(X;Y_1)+I_\pi(X;Y_2\mid Y_1)$. Thus the second step receives
credit for what it adds after seeing the first report.

How much would we overcount by adding two unconditional gains? For
each fixed plan, the two reports are independent conditional on the
starting state. The dynamics are deterministic and the sensor draws
are independent given the states. Expanding the entropies gives

$$
I_\pi(X;Y_1)+I_\pi(X;Y_2)-I_\pi(X;Y_1,Y_2)
= I_\pi(Y_1;Y_2).
$$

The four excesses in plan order are 0.032406, 0.030959, 0.029205
and 0.030934 nats. With dependent reports given $X$, the right side
would also subtract $I_\pi(Y_1;Y_2\mid X)$, so the sign could change.

Normalizing each fixed log preference vector adds
the same constant to every plan cost. The plan probabilities are unchanged.
This convention permits negative costs. It evaluates expected free energy
at a fixed forecast and leaves generalized free energy outside the example.

## Which decision question does the posterior answer?

Apply an inverse temperature $\gamma\ge0$ to the costs and retain the
policy prior $h$. The resulting law is
$Q_\gamma(\pi)=h_\pi e^{-\gamma G_\pi}/\sum_j h_j e^{-\gamma G_j}$.
The GEO_INFER fixture uses $\gamma=1$ and the first movement of a most
probable plan. The $\gamma=24$ column is a sensitivity analysis with
the same four costs.

| Index | Plan | Prior | $G_\pi$ | $Q_1$ | $Q_{24}$ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Stay, stay | 0.10 | −0.799890 | 0.106574 | 0.344871 |
| 1 | Stay, switch | 0.20 | −0.744251 | 0.201613 | 0.181451 |
| 2 | Switch, stay | 0.30 | −0.692445 | 0.287152 | 0.078500 |
| 3 | Switch, switch | 0.40 | −0.747801 | 0.404661 | 0.395178 |

At unit precision plan 0 has the smallest expected free energy and plan
3 has the largest posterior mass. At precision 24 plan 3 remains the
mode, with mass 0.395178. Yet the plans starting with stay carry a
total of 0.526322. Reporting the mode answers a question about a
complete plan. Marginalizing before taking a mode answers a question
about the first movement. A model comparison should specify the
decision rule as well as the cost.

## Why are there exactly two switching points?

Plan 3 strictly dominates plans 1 and 2 in prior mass and in cost.
Only plans 0 and 3 can maximize $Q_\gamma$. Set
$a=G_3-G_0$, $b=G_1-G_3$ and $c=G_2-G_3$. All are positive and
$a>2b$. Plans 0 and 3 tie once, at $\gamma=\log(4)/a\approx26.614107$.

The sign of the marginal mass of stay minus that of switch is the
sign of the following function, obtained by dividing the unnormalized
difference by $e^{-\gamma G_3}$.

$$
D(\gamma)=0.1e^{a\gamma}+0.2e^{-b\gamma}-0.3e^{-c\gamma}-0.4.
$$

At zero $D(0)=-0.4$. Its derivative is bounded below by
$0.1a-0.2b>0$ on the nonnegative half-line. At the plan tie, the terms
for plans 0 and 3 cancel and $D$ is positive. The remaining ratio is
$Q_\gamma(1)/Q_\gamma(2)=(2/3)e^{(c-b)\gamma}>1$ there. Bisection
locates the unique action tie near 21.475044. Between these switching
points the two decision rules disagree. At either endpoint one rule
ties. Use the unrounded costs and priors to reproduce the thresholds.

The [regression test](test_policy_marginals.py) checks the four costs,
the unit-precision consumer values, the marginal equality, the plan
tie and the strict inequalities used above. See the
[interchange guide](README.md) for the separate artifact validation
and the [JAX comparison](../../gnn/implementations/jax.md#expected-free-energy-mechanics)
for an example where the score itself changes.
