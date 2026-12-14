# Three free-energy questions for two coupled agents

A north agent reports two readings of one variable. A south agent reports a
mixture of its position, velocity and the northern state. Correlated noise
links the agents, and dynamics link the four observation times. What does
the recorded path tell us? How would we score the forecast before seeing it?
Which future belief would best compromise between the forecast and a
declared preference?

## Reproduce the coupled calculation

From the root of a [frozen development checkout](../../README.md#runtime-defaults-and-required-profiles), run

```bash
uv run --frozen python examples/gaussian_paths/compare.py
uv run --frozen python -m pytest tests/gnn/test_gaussian_paths.py -q --no-cov
```

[The example](compare.py) reads the [coupled Gaussian model](../../input/gnn_files/continuous/joint_gaussian_agents.md)
through the GNN extractor. Keep the three specified controls fixed throughout.
The model contains no outcome preference. For this calculation alone we
choose a centered Gaussian preference over the twelve readings with
covariance $V=I+\mathbf{1}\mathbf{1}^{\top}/12$. This permits twice as much
variance along the common direction as along each orthogonal direction.

| Quantity | What varies | Value in nats |
| --- | --- | ---: |
| Variational free energy (VFE) at the path posterior | The belief explains the recorded data | 7.035971 |
| Expected free energy (EFE) of the forecast | Average over the forecast's possible readings | 12.150491 |
| Minimum prospective generalized free energy (GFE) term | Optimize a joint future belief with the channel held fixed | 11.058985 |
| Excess of the forecast over that minimum | Sum of two KL divergences | 1.091506 |

Only the last two prospective scores enter this excess. No control is
selected, and the observed posterior does not use the preference.

## Retain cross-agent and cross-time uncertainty

Stack the states and observations **by time** into $X$ and $Y$. Write
$r=N(m,P)$ for the latent forecast. To construct it, form the block
lower bidiagonal matrix $D$ with $I$ on the diagonal and $-F$ immediately
below it. Then $DX$ consists of the initial state and the three controlled
increments. Its mean stacks the initial mean and the three control effects.
Its covariance is $\operatorname{diag}(P_0,Q,Q,Q)$ by independence across
time. Solve with $D$ to recover the mean and with $D$ and $D^\top$ to
recover the full path covariance. Independence of the innovations permits
correlations **within** each block.

Write $A$ for the channel $Y=HX+\epsilon$ with independent
$\epsilon\sim N(0,R)$, and $bA$ for the induced law of $Y$ under belief $b$.
Here $H,R$ stack the source's measurement and noise matrices along the
block diagonal. The argument below allows any finite rectangular $H$,
including rank deficiency. Require $P,R,V$ symmetric positive definite.
Use natural logarithms and Lebesgue density in the declared coordinates.
The preferred outcome law is $c=N(d,V)$. Write $D_{\rm KL}$ for divergence.

## Condition on a recorded path

For fixed $y$, let $q_y$ be the posterior from $r$ and $A$. Bayes' rule gives

$$
F_y(b)=D_{\rm KL}(b\Vert r)-\mathbb E_b\log A(y\mid X)
      =D_{\rm KL}(b\Vert q_y)-\log p_r(y).
$$

The minimum equals the negative log density of the record under
$rA=N(Hm,HPH^\top+R)$. The calculation conditions the entire path.
Earlier marginals can depend on later readings. The terminal mean
$(0.212318,-0.159379,-0.097125)$ and terminal covariance agree with a
recursive filter that sees each reading once. Its innovation log
densities also sum to the joint log density.

## Score the forecast and choose a future belief

Let $a=\tfrac12\log((2\pi e)^k\det R)$, the conditional differential
entropy for $k$ observations. The **risk plus ambiguity** convention gives

$$
G(r)=D_{\rm KL}(rA\Vert c)+a
    =\mathbb E_{rA}[-\log c(Y)]-I_r(X;Y).
$$

The second form follows from $I_r(X;Y)=h(rA)-a$. For one prospective
GFE term we vary the entire path law $b$, keeping the joint factorization
$b(dx)A(dy\mid x)$ fixed. Define

$$
J(b)=D_{\rm KL}(b\Vert r)+D_{\rm KL}(bA\Vert c)+a.
$$

Now $J(r)=G(r)$. We allow **all** path beliefs with finite second moments
and finite displayed divergences. Additional transition constraints,
policy priors or a different prospective factorization change this problem.
The calculation is a dense, finite-dimensional example. Long trajectories
would need a method that exploits sparsity.

## Find the optimum without assuming commuting covariances

For a Gaussian trial $b=N(u,S)$, set $U=HSH^\top+R$ and
$K=P^{-1}+H^\top V^{-1}H$. Up to constants independent of $u,S$,
twice the objective is

$$
(u-m)^\top P^{-1}(u-m)+(Hu-d)^\top V^{-1}(Hu-d)
+\operatorname{tr}(KS)-\log\det S-\log\det U.
$$

Differentiate using $d\log\det S=\operatorname{tr}(S^{-1}dS)$. We seek

$$
Ku=P^{-1}m+H^\top V^{-1}d,\qquad
K=S^{-1}+H^\top U^{-1}H.
$$

Write $K=LL^\top$, $R=CC^\top$ and $B=L^{-\top}$. Set $S=BTB^\top$,
$M=C^{-1}HB$. Multiplying the covariance equation on the left by $B^\top$
and on the right by $B$ gives

$$
I=T^{-1}+M^\top(I+MTM^\top)^{-1}M.
$$

Use a complete orthonormal basis of right singular vectors of $M$. For a
squared singular value $\lambda$ (include zeros for every null direction),
choose the corresponding eigenvalue $t$ of $T$ by solving

$$
1=\frac1t+\frac{\lambda}{1+\lambda t},\qquad
t=1+\frac{\lambda}{1/2+\sqrt{1/4+\lambda^2}}.
$$

The right side of the first equation decreases from infinity to zero for
$t>0$. The second expression has no division by $\lambda$ and returns
$1$ on null directions. Substitution via the singular value decomposition
verifies the matrix equation. Since $1\le t<2$, the optimal covariance lies
between $K^{-1}$ and $2K^{-1}$ in the positive semidefinite order, with a
strict upper bound. Both the observation noise and the preference enter
the choice of covariance, while the optimum mean is independent of $R$.

## Certify the optimum over non-Gaussian competitors

Denote the constructed Gaussian by $b_*=N(u,S)$. Subtract the following
two candidate error terms from $J(b)-J(b_*)$.

$$
D_{\rm KL}(b\Vert b_*)+D_{\rm KL}(bA\Vert b_*A).
$$

Expanding the divergences leaves the difference between the expectations
under $b$ and $b_*$ of the same function

$$
g(x)=\log\frac{b_*(x)}{r(x)}
 +\mathbb E_{Y\sim A(\cdot\mid x)}\log\frac{(b_*A)(Y)}{c(Y)}.
$$

Both log ratios are quadratic. In coordinates $z=x-u$, the linear
coefficient of $g$ is $P^{-1}(u-m)+H^\top V^{-1}(Hu-d)$ and its Hessian
is $K-S^{-1}-H^\top U^{-1}H$. Both vanish by the equations above. Thus
$g$ is constant, so the two candidate terms sum **exactly** to the excess.
The state divergence vanishes only at $b=b_*$, proving uniqueness over
the stated class. The observation divergence is bounded by the state
divergence because sending both laws through the same channel preserves
their joint KL and marginalizing cannot increase it. Consequently

$$
D_{\rm KL}(b\Vert b_*)\le J(b)-J(b_*)\le 2D_{\rm KL}(b\Vert b_*).
$$

## Bound the cost of retaining an old belief after a preference change

Change only the preference mean from $d$ to $d+\delta$, with $V$ fixed.
The optimal covariance $S$ stays fixed. The optimal mean moves by
$\Delta=K^{-1}H^\top V^{-1}\delta$. Let $E_d(b)=J_d(b)-\min J_d$.
If an agent retains the previous optimum $b_d$ under the new preference,
its **regret** is the excess $E_{d+\delta}(b_d)$. Both KL terms in the
error identity now compare Gaussians with the same covariance. Hence

$$
\begin{aligned}
\rho &= E_{d+\delta}(b_d) \\
 &=\tfrac12\Delta^\top (S^{-1}+H^\top U^{-1}H)\Delta \\
 &=\tfrac12\Delta^\top K\Delta \\
 &=\tfrac12\delta^\top
 \left[V^{-1}-(V+HPH^\top)^{-1}\right]\delta .
\end{aligned}
$$

The last step follows by multiplying
$V^{-1}-V^{-1}HK^{-1}H^\top V^{-1}$ by $V+HPH^\top$ to get $I$.
This proves $0\le\rho\le\tfrac12\delta^\top V^{-1}\delta$, the KL
between the two preferences. The regret is independent of measurement
noise $R$. It vanishes exactly when $H^\top V^{-1}\delta=0$, even if
the preferences differ. The upper bound is strict for a nonzero shift
at finite covariance, but its ratio can approach one as the signal
variance grows along that direction.

For the coupled model, shifting **every** preference mean by $0.5$
costs **0.328608 nats** if we retain the old optimum. The preference KL
bound is **0.750000 nats**. No recorded measurement enters either number.

### What if the original belief was already approximate?

Write $w=\mathbb E_b X$. In the error identity, center each law at
its own mean. Expanding the Gaussian reference log densities separates
the mean displacement from the centered divergences, giving

$$
E_d(b)=C_b+\tfrac12(w-u_d)^\top K(w-u_d).
$$

Here $C_b$ is the sum of the two centered KL terms. It is nonnegative
and unchanged by a shift in $d$, since the optimal covariances are fixed.
Thus $\sqrt{E_d(b)}$ is the norm of the vector formed by adjoining
$\sqrt{C_b}$ to $L^\top(w-u_d)/\sqrt 2$. The reverse triangle inequality
applied before and after the shift gives

$$
\left|\sqrt{E_{d+\delta}(b)}-\sqrt{E_d(b)}\right|\le\sqrt{\rho}.
$$

Equality holds at the previous optimum and also for a Gaussian belief
of covariance $S$ centered at $u_d-\Delta$. This bound applies to the
same admissible law $b$ on both sides. A change in preference covariance
would also change the centered terms and requires separate analysis.

## Check what depends on coordinates

An invertible linear transformation $Y'=ZY$ applied to the observations,
channel and preference shifts each of $F,G,J$ by $\log|\det Z|$. The KL
terms, mutual information and objective **differences** stay fixed.
A consistent invertible change of latent coordinates leaves all three
scores unchanged. Continuous density scores can be negative.

[The tests](../../tests/gnn/test_gaussian_paths.py) compare the solution
with a five-parameter numerical search for correlated, noncommuting
matrices, integrate a two-component Gaussian mixture by quadrature and
repeat the coordinate checks with a reflection and shear. These checks
exercise the implementation. The algebra above supplies the argument
for general finite dimension.

See the [single-sensor derivation and references](../../docs/gnn/tutorials/gaussian_functionals.md)
for the scalar case and the [state-space guide](../../docs/gnn/state_space_models.md)
for the distinction between source declarations, filtering and planning.
