# Filtering and smoothing across a missing observation

Suppose a position sensor reports zero at time zero and one at time one. At time one quarter the sensor is silent. What should we infer there? The answer depends on when the question is asked.

[Explore the interactive example](irregular_sampling.html) · [Choose a state-space model](../state_space_models.md) · [Inspect the independent checks](../../../tests/analysis/test_linear_diffusion.py)

## Define a continuous law before choosing the sample times

Let position and velocity evolve as $dp=v\,dt$ and $dv=\sqrt{q}\,dB$ with $B$ a standard Brownian motion. Use a zero-mean independent unit-variance Gaussian prior. The sensor measures position with independent Gaussian errors of variance $r$. With a gap $h$, the matrix exponential and integrated process covariance give

$$
F_h=\begin{pmatrix}1&h\\0&1\end{pmatrix},\qquad
Q_h=q\begin{pmatrix}h^3/3 &h^2/2\\ h^2/2 & h\end{pmatrix}.
$$

Noise enters only through velocity, yet both state coordinates have uncertainty after any positive gap when $q>0$. Indeed $\det Q_h=q^2 h^4/12$. Reusing a covariance calibrated at another gap would change the model.

## Check the estimate two ways

The first reading reduces the variance of position to $a=r/(1+r)$. Its mean remains zero. For $0<t<1$, write $V_t$ for the filtered position variance and $C_t$ for the conditional covariance of position at $t$ with the final reading, given the first reading. Direct integration gives

$$
V_t=a+t^2+qt^3/3,\qquad C_t=a+t+q(t^2/2-t^3/6).
$$

The last reading has conditional variance $S=a+1+q/3+r$. If its value is $y$, the smoothed position has mean $C_ty/S$ and variance $V_t-C_t^2/S$. In particular, $q=2$, $r=1/4$ and $t=1/4$ give $C_t=487/960$ and $S=127/60$. With $y=1$ the estimate changes from zero to $487/2032$. Changing the final reading changes the mean. The covariance depends on the schedule and the noise laws.

## Run the example

In a [configured checkout](../../SETUP.md) with SciPy available, run the following code at the repository root. The optional `ml-ai` dependency group declares SciPy. The [implementation](../../../src/gnn/analysis/linear_diffusion.py) uses a block exponential, Cholesky solves and a backward smoothing pass.

```python
import numpy as np
from gnn.analysis.linear_diffusion import LinearDiffusion
from gnn.extract.continuous_spec import extract_continuous_spec

model = LinearDiffusion(
    drift=[[0, 1], [0, 0]],
    spectral_density=[[0, 0], [0, 2]],
    H=[[1, 0]],
    R=[[0.25]],
    prior_mean=[0, 0],
    prior_cov=np.eye(2),
)
trace = model.infer(
    times=[0, 0.25, 1],
    measurements=[[0], [0], [1]],
    observed=[[True], [False], [True]],
)
np.testing.assert_allclose(trace.filtered_mean[1, 0], 0)
np.testing.assert_allclose(trace.smoothed_mean[1, 0], 487 / 2032)

# A separate, equally spaced model can enter the regular GNN extractor.
regular = extract_continuous_spec(model.regular_spec(0.25, 5))
np.testing.assert_allclose(regular.Q, [[1 / 96, 1 / 16], [1 / 16, 1 / 2]])
```

## Preserve the observation protocol

- The prior is defined at the first timestamp. Strictly increasing timestamps determine the gaps.
- The measurement matrix has one row per timestamp and one column per channel. All entries must be finite. A false mask entry omits that channel. The filter ignores the middle zero because its mask entry is false. Replacing it with any other finite value leaves the estimate unchanged.
- When only some channels are observed, select the matching rows of $H$ and the principal submatrix of $R$. A missing row adds no observation log density. The schedule is treated as fixed. Informative missingness needs a model of the reporting process.
- The model assumes a constant drift and diffusion, independent increments and additive Gaussian sensor errors. It has no control input. The prior and sensor covariances must be positive definite. The backward pass requires nonsingular predicted state covariances.
- `regular_spec` returns an in-memory parameter mapping for one fixed interval. It checks the native extractor’s stronger requirement of positive definite sampled process noise. It does not serialize an irregular schedule or add a renderer. The [oscillator example](../../../input/gnn_files/continuous/damped_oscillator_bias.md) keeps its declared discrete update.

## Further reading

See [Van Loan on matrix exponential integrals](https://doi.org/10.1109/TAC.1978.1101743), [Särkkä and Solin on linear stochastic differential equations](https://doi.org/10.1017/9781108186735) and [Rauch, Tung and Striebel on smoothing](https://doi.org/10.2514/3.3166).
