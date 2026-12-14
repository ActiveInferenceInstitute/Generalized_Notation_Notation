# Which observations test a transition law?

The first observation checks the prior and sensor. A second observation is the earliest opportunity to test a transition. This distinction matters when a formal coefficient bound and a successful runner invocation describe the same model.

[Compare the estimates interactively](ou_prediction.html) · [Inspect the generated-runner tests](../../../tests/render/test_continuous_renderers.py) · [Explore irregular sampling](irregular_sampling.md)

## From continuous time to a stationary observation law

Consider the scalar Ornstein–Uhlenbeck process with drift $-X_t$, diffusion coefficient $\sqrt{2}$, and initial law $N(0,1)$. Sample at unit intervals and add independent unit Gaussian sensor noise. Index the first sample by one. The discrete model has

$$
X_{j+1}=F X_j+\eta_j,\qquad Y_j=X_j+\epsilon_j,
\qquad F=e^{-1},\quad Q=\operatorname{Var}(\eta_j)=1-e^{-2}.
$$

All innovations are independent of the prior and of one another. The relation $F^2+Q=1$ keeps the marginal state variance equal to one. Consequently $\operatorname{Cov}(X_i,X_j)=e^{-|i-j|}$.

## How the first two observations separate the models

The posterior after observing $y_1$ has mean $y_1/2$ and variance $1/2$ for any choice of $F$ and $Q$. Before observing $y_2$, the predictive state variance is $V=F^2/2+Q$. The second posterior variance is $V/(1+V)$. Changing $|F|$ or $Q$ alone now changes the answer, independently of which values the sensor reports.

| Assumed dynamics | First posterior variance | Second posterior variance |
| --- | ---: | ---: |
| Stationary reference | 0.500000 | 0.482491 |
| Replace only the decay by 0.5 | 0.500000 | 0.497403 |
| Replace only the process variance by 0.5 | 0.500000 | 0.362110 |

This check can detect the two substitutions in the table. A single variance cannot identify both parameters. Any two pairs with the same $F^2/2+Q$ have the same second posterior variance. Their predictive means can still differ. For example, the discrete model with $-F$ has exactly the same variance at every step as the model with $F$. Given identical observations, the second posterior means differ by $F y_1/(1+V)$ in the order positive minus negative. This sign change is a control outside the scalar OU family.

## Check each prefix without reproducing the filter

For a prefix of length $n$, form the matrix $C_{ij}=e^{-|i-j|}$ for $1\le i,j\le n$. Let $k$ be its last column. Solve $(C+I)w=k$ using the observation covariance. The conditional state law is

$$
X_n \mid Y_{1:n}=y \sim N\!\left(w^\mathsf{T}y,\ 1-k^\mathsf{T}w\right).
$$

The renderer test constructs this joint law independently at every prefix. Choosing an earlier column of $C$ and using readings beyond that time would instead test smoothing. The first smoothed variance is strictly smaller than $1/2$ when the second observation is informative.

## Reproduce the numerical check

From the repository root with the locked development environment, run

```sh
uv run --locked --extra dev python -m pytest tests/render/test_continuous_renderers.py -k 'test_ou_' --no-cov -q
```

The tests render and execute JAX programs with eight readings for seeds 7 and 42. They compare both posterior quantities with the joint-law calculation using absolute tolerance $10^{-12}$ and zero relative tolerance. Two additional programs change one coefficient at a time. Each control uses its own readings, and the second posterior variance must deviate by more than $10^{-3}$.

The [historical bridge execution](https://github.com/ActiveInferenceInstitute/fep_formal/tree/717a2279cf1e7509b046599e5020ff7addd63553/specs/gnn-runner-execution) used one observation. Leave that input and receipt intact. In a derived scalar experiment, set the requested run length with `num_timesteps` under `ModelParameters`. Record the corresponding `ModelTimeHorizon` under `Time` when extending this finite model. Changing only the latter leaves the explicit simulation length in place.

A third control reverses the transition sign and checks both the variance agreement and the difference of the second means.

The experiment measures filtering on a small stationary family. It gives no general guarantee about every renderer, every time discretization or all floating-point inputs. The [static scalar proof](https://github.com/ActiveInferenceInstitute/fep_formal/tree/717a2279cf1e7509b046599e5020ff7addd63553/specs/gnn-bridge-q7-continuous-ou-proof) concerns coefficients and real-arithmetic prediction bounds.
