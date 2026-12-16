---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# What the implementation evidence establishes {#sec:artifacts_evidence}

The sensor experiments below use stated model parameters. We give their derivations and test the numerical results independently. The implementation survey uses a different source of evidence. Its counts and figures come from repository artifacts at commit `eb977d6e6`.

In the finite example, summing the posterior vectors with their predictive weights recovers the prior. In the oscillator, an independent computation using precision matrices recovers both the updated mean and covariance. The first identity tests normalisation. The second is sensitive to the order of prediction and observation and to correlations between measurements. [@sec:atlas] gives the calculations and the implementation paths.

There is also a negative result. Replacing the oscillator transition by an identity matrix preserves the dimensions of every input, yet destroys the two-sample observability argument. This separates a structural check from a scientific test of the dynamics. The result concerns this pair of specified models. Establishing that a generated backend preserves it requires checking the same contrast after translation.

## How do observation times affect state estimates? {#sec:missing_reading}

Take position $p$ and velocity $v$ with $dp=v\,dt$ and $dv=\sqrt{2}\,dB$. Give the two coordinates independent standard normal priors at time zero. The sensor observes position with independent Gaussian noise of variance $1/4$. It reports zero at time zero and one at time one. What can we say about position at time $1/4$?

By [@eq:diffusion], a gap of duration $h$ gives

$$
F_h=\begin{pmatrix}1&h\\0&1\end{pmatrix},\qquad
Q_h=\begin{pmatrix}2h^3/3&h^2\\h^2&2h\end{pmatrix}.
$$ {#eq:integrated_acceleration}

The determinant of $Q_h$ is $h^4/3$. Noise enters through velocity alone but produces a nonsingular joint covariance over any positive gap. The first observation leaves the position mean at zero and reduces its variance to $1/5$. At any intermediate time $t$, before seeing the final observation, the position variance is $V_t=1/5+t^2+2t^3/3$. Its covariance with the final reading, conditional on the first reading, is

$$
C_t=\tfrac15+t+2\int_0^t(t-s)(1-s)\,ds=\tfrac15+t+t^2-t^3/3 .
$$ {#eq:cross_epoch}

The conditional variance of the final reading is $S=V_1+1/4=127/60$. Scalar Gaussian conditioning now gives a smoothed mean $C_t/S$ and variance $V_t-C_t^2/S$. At $t=1/4$ the filtered mean is zero, while $C_t=487/960$ gives the smoothed mean $487/2032$. The improvement in precision depends on the measurement times and covariances. The direction of the correction depends on the reading.

The numerical tests compare this fraction with the backward pass. They also assemble a full joint Gaussian for a different schedule with correlated sensor noise, remove the unobserved coordinates and condition directly. That comparison tests the filtered moments, smoothed moments and observation log density independently of the sequential implementation. Removing an externally omitted measurement time must preserve the endpoint distribution by [@eq:diffusion_composition].

**Which readings can detect an incorrect transition?** Consider a stationary scalar Ornstein–Uhlenbeck process sampled at unit intervals. The initial state is standard normal. The decay is $F=e^{-1}$ and the independent Gaussian innovation has variance $Q=1-F^2$. A sensor reports the state plus independent standard normal noise. The first reading $y_1$ gives posterior mean $y_1/2$ and variance $1/2$ before either transition coefficient has been used.

Write $V=F^2/2+Q$ for the next predictive variance. Compare the original model with a discrete alternative that reverses the sign of $F$. Given the same readings, their second posterior variances agree, while their means satisfy

$$
P_2^{+}=P_2^{-}=\frac{V}{1+V},\qquad
m_2^{+}-m_2^{-}=\frac{F y_1}{1+V}.
$$ {#eq:ou_transition_sign}

Indeed, the two predicted means are $\pm F y_1/2$. The update multiplies each by $1/(1+V)$ and adds the common term $Vy_2/(1+V)$. The variance recursion depends on $F$ only through its square, so even a complete variance trace cannot identify the sign.

The JAX renderer tests compare the filter to direct Gaussian conditioning on each prefix. The latent covariance has entries $e^{-|i-j|}$, and the sensor adds the identity to the observation covariance. Replacing the decay or process variance separately by $1/2$ changes the second posterior variance. Reversing the sign tests a different failure that only the mean comparison detects.

**How does the precision of a report change the posterior?**

A thermometer displays the centre of a bin. Treating that number as an exact
sample discards the distinction between two likelihoods. To isolate the
difference, let $X\sim N(\mu,P)$ and $Y=X+\epsilon$ with independent
$\epsilon\sim N(0,R)$ and $P,R>0$. The point and interval models in
`examples/boundary/` distinguish a point reading from a report of the
event $B=\{y-h\le Y<y+h\}$, with $h>0$. The second model supplies the
half-width and the convention that $y$ is the centre.

Write $S=P+R$ and $K=P/S$. At a known reading $u$ the posterior has
mean $\mu+K(u-\mu)$ and variance $KR$. Averaging over the truncated
forecast and using total variance gives

$$
\begin{aligned}
\mathbb E[X\mid B] &= \mu+K(\mathbb E[Y\mid B]-\mu),\\
\operatorname{Var}(X\mid B) &= KR+K^2\operatorname{Var}(Y\mid B).
\end{aligned}
$$ {#eq:bin_conditioning}

The extra term in [@eq:bin_conditioning] is strictly positive. Conditioning
on the centre alone understates the uncertainty. Splitting the bin in two
and mixing the two posterior laws in proportion to their predictive masses
recovers the same moments. The tests also integrate the prior times the
conditional bin probability directly over $X$.

At the exact posterior, [@eq:vfe] gives $-\log\Pr(B)$ for the interval.
For a change of units $Y'=aY+b$ with $a>0$, transforming both endpoints
preserves that value. The point observation has a density relative to the
chosen coordinate. Its negative log density increases by $\log a$.
Thus the declared observation form determines even the transformation
law of the score.

**How much of a measurement survives a single bit?**

The third example, `examples/boundary/threshold.md`, always delivers a
bit $D$ indicating whether $Y\ge t$. It gives neither the magnitude nor
a bin centre. Let $c=(t-\mu)/\sqrt S$, let $\phi,\Phi$ denote the standard
normal density and distribution function, and write $\pi_-=\Phi(c)$ and
$\pi_+=1-\Phi(c)$. The two conditional means shift from $\mu$ by
$-P\phi(c)/(\sqrt S\,\pi_-)$ and $P\phi(c)/(\sqrt S\,\pi_+)$ respectively.
By total variance, the reduction in expected squared error from observing
the bit and reporting the posterior mean is

$$
P-\mathbb E[\operatorname{Var}(X\mid D)]
=\operatorname{Var}(\mathbb E[X\mid D])
=\frac{P^2}{S}\frac{\phi(c)^2}{\pi_-\pi_+}.
$$ {#eq:threshold_reduction}

A full reading reduces the expected squared error by $P^2/S$. At $t=\mu$,
[@eq:threshold_reduction] therefore gives a retained fraction of $2/\pi$.
This dimensionless fraction measures prediction under squared loss.
The surprise of either report at that threshold is $\log 2$ nats. The
distinction also matters when delivery itself is uncertain.

## Comparing repeated and complementary measurements {#sec:sign_plans}

Set $m=T=0$ and $s=r=1$ in [@eq:silence]. No scheduled measurement leaves the mean at zero. A scheduled attempt with no alarm gives a posterior mean of $-1/\sqrt{\pi}$ if delivery is reliable. At $p=1/3$, the silence probability is $2/3$, and either cause of silence has posterior probability $1/2$. The mean becomes $-1/(2\sqrt{\pi})$ and the variance $1-1/(4\pi)$. Observing the reporting schedule changes the inference even when the record contains no numerical reading.

Now suppose delivery is reliable and the question is whether $X>0$. We can take two binary readings of the same standard normal state. Each reports the sign of the state plus centred Gaussian noise. Instrument A has noise standard deviation $1/\sqrt{3}$ and B has standard deviation $1$. The noise pair is jointly Gaussian and independent of $X$. Repeating an instrument introduces a noise correlation $\rho\in[0,1]$. Different instruments have independent errors in the analogue measurements, though the readings share a state. Each plan fixes both choices before either observation.

For scales $u,v$, put $c=\rho$ for a repeat and $c=0$ otherwise. Two centred Gaussian projections have different signs with probability equal to their angle divided by $\pi$, by rotational symmetry in their span [@goemans1995]. The first report's sign error $e_u$ and the disagreement probability $d$ therefore satisfy

$$
e_u=\frac{\arctan u}{\pi},\qquad
d=\frac{1}{\pi}\arccos\!\left(
\frac{1+cuv}{\sqrt{1+u^2}\sqrt{1+v^2}}\right).
$$ {#eq:sign_disagreement}

By simultaneous sign symmetry these rates also hold given $X>0$. In the order $(++,+-,-+,--)$, the probability vector conditional on a positive state is

$$
R=\tfrac{1}{2}(2-e_u-e_v-d,\ e_v-e_u+d,\ e_u-e_v+d,\ e_u+e_v-d).
$$ {#eq:sign_cells}

The row for a negative state is the reverse $R^*$. Hence the information about $S=\mathbf{1}_{X>0}$ in nats is $I=D_{\mathrm{KL}}(R\Vert(R+R^*)/2)$. Under a uniform preference over the four report pairs, the joint expected free energy for this target is $G=\ln 4-I$.

For AA, write $b=1-2e_u=2/3$ and $q=1-d$. Discordant reports leave the sign equiprobable. Only agreement contributes to the gain. With binary entropy $h$ in nats,

$$
I_{\mathrm{AA}}=q[\ln 2-h((1-b/q)/2)],\qquad
\frac{dI_{\mathrm{AA}}}{dq}=\tfrac{1}{2}\ln(1-b^2/q^2)<0.
$$ {#eq:repeat_gain}

As $\rho$ increases, $d$ decreases strictly. The AA gain falls from $0.344286$ to $0.242586$ nats. The AB gain stays at $0.290902$. There is exactly one crossing, at $\rho\simeq0.652836$. A sum of single-report gains would prefer AA throughout. Even independent noise draws can produce redundant evidence about a shared target.

At $\rho=0.75$, take prior probabilities proportional to $(1,8,5,6)$ in the order AA, AB, BA, BB. With unit precision, [@eq:policy] assigns these plans probabilities $(0.05149,0.41555,0.25972,0.27324)$. AB is the modal plan, yet the probability of starting with B is $0.53296$. An executor must specify whether it selects a sequence, selects an action by marginal probability or samples. These calculations compare fixed plans. Allowing the second choice to depend on the first report would enlarge the decision problem.

To test which claims carry over to a finite representation, encode each fixed plan as one GNN model. Use the sign as the hidden state and the entire report pair as one observation. Place $R$ and $R^*$ in the two columns of the likelihood matrix. The columns preserve the dependence of the two reports. Even independent measurement errors leave a shared, unknown magnitude after conditioning on the sign. A product of two separate sign likelihoods would generally change the experiment.

A direct evaluation of the finite model gives an independent check. For $Y=(Y_1,Y_2)$ and uniform preference $U$, risk plus ambiguity is

$$
D_{\mathrm{KL}}(P(Y)\Vert U)+H(Y\mid S)
=\ln4-H(Y)+H(Y\mid S)=\ln4-I(S;Y).
$$ {#eq:sign_risk}

The finite representation thus preserves inference about the sign and the specified decision score. It discards the continuous magnitude. The four models each hold the instrument sequence fixed, so the comparison across plans remains external.

## What can a pair of individually uninformative reports reveal? {#sec:paired_information}

The joint observation in [@eq:sign_risk] matters even when each report alone is independent of the state. Consider a different finite instrument. Let the hidden state $X$ and a fresh bit $Y$ be independent and fair. A second report $Z=X \oplus Y \oplus N$ uses an independent noise bit with $P(N=1)=e$. Holding the state fixed, the likelihood column for $X=0$ assigns probabilities $(1-e,e,e,1-e)/2$ to the ordered pairs $00,01,10,11$. The other column exchanges $e$ and $1-e$.

Both report margins are fair in either column. The pair is uniform after averaging over the state. Observing the pair reveals a noisy copy of $X$ through its parity. Write $h$ for binary entropy in nats and $c_i>0$ for the four joint preferences with $\sum_i c_i=1$. With fair preferences for the separate reports, the difference between their combined expected free energy and the joint cost is

$$
G_Y+G_Z-G_{Y,Z}
=\ln 2-h(e)+\frac{1}{4}\sum_{i=1}^4\ln(4c_i).
$$ {#eq:pair_gap}

Indeed, the separate costs sum to $\ln 4$. The joint ambiguity is $\ln 2+h(e)$ and the risk is the divergence from the uniform pair law to $c$. Thus uniform preferences leave exactly the information in the parity bit. At a fair flip this information vanishes.

The sign can also change while the observation law stays fixed. At $e=1/4$, exponentiating four times [@eq:pair_gap] gives $(27/16)\prod_i(4c_i)$. Set $U=19/10$ and $L=1/U$. The ratio vector $(L,2-L,2-L,L)$ preserves fair margins and has product above $16/27$. The vector $(L,L,U,4-2L-U)$ allows the margins to change and has product below $16/27$. Each vector sums to four and obeys the same bounds $[L,U]$. The two rankings therefore differ. This calculation compares two admissible preferences without assuming either is optimal.

The single-action implementation in `gnn.analysis.finite_energy` evaluates information directly from the channel columns. The corresponding tests in `tests/analysis/test_efe_components.py` also compute expected posterior divergence for an asymmetric meter. This checks the expected cost decomposition separately from the observed and generalized functionals.

### How can a near tie be decided exactly? {#sec:exact_log_sign}

For rational inputs, the sign in [@eq:pair_gap] can be decided without evaluating a logarithm. More generally, let $w_i$ be rational coefficients and $x_i$ positive rational numbers. Omit zero coefficients, including any zero-mass entropy terms. Choose a positive common denominator $d$ for the coefficients and write $k_i=dw_i$. Monotonicity of the logarithm gives

$$
\operatorname{sgn}\left(\sum_i w_i\ln x_i\right)
=\operatorname{sgn}\left(\prod_{k_i>0}x_i^{k_i}
-\prod_{k_i<0}x_i^{-k_i}\right).
$$ {#eq:exact_log_sign}

Both products are positive, with empty products equal to one. Clearing their denominators reduces the decision to an integer comparison. Equal products certify an exact tie for the specified rational model. The implementation in `gnn.analysis.log_contrast` limits the sizes of the integers before raising them to powers. Exceeding that budget leaves the comparison unresolved. The decision applies to the original inputs and says nothing about uncertainty in fitted probabilities.

## Can a correct observation law conceal a forecast error? {#sec:clocked_forecast}

Consider a reduction of [@sec:clocked_detector] that retains only a first-order sign chain with the correct adjacent sign transitions. It preserves every probability of the first two binary reports. It also makes the endpoint signs conditionally independent given the middle sign. In [@eq:clocked_signs] this replaces $c_{0,2}$ by $c_{0,1}c_{1,2}$. Define $\Delta=c_{0,2}-c_{0,1}c_{1,2}$.

For positive finite gaps, $\Delta>0$. Given the middle signal value the endpoints are independent. Their conditional sign means are strictly increasing functions of that value. Conditioning on the middle sign alone leaves a continuous distribution of magnitudes, hence a strictly positive covariance between these functions. By symmetry this conditional covariance equals $\Delta$.

Let $P$ and $Q$ denote the exact and reduced joint laws of the two reports and the future sign and link. Each sign path contributes a signed difference $\Delta s_0s_2/8$ before weighting by the link law. When the first link is down, summing over $s_0$ cancels the difference. When it is up, the first report fixes $s_0$ and the target includes $s_2$. All surviving contributions within a cell therefore have the same sign. Summing absolute differences gives

$$
\lVert P-Q\rVert_{\mathrm{TV}}=\frac{a\Delta}{2}.
$$ {#eq:clocked_tv}

For a concrete check, set both correlation half-lives to one time unit, $a=2/3$ and the times to $(0,1,3)$. Under both models the probability of an alarm followed by silence is $4/27$. The exact model assigns a larger probability to a third alarm. In the finite GNN representation the hidden categories are the four future sign and link combinations. Each likelihood column gives the earlier record pair conditional on one category. Bayes' rule then recovers the exact forecast at the chosen time. Changing the clock requires a new likelihood.

**When the forecast changes the preferred instrument.** Keep the forecast time fixed. An ordinary link sends an alarm only for a positive sign with a working channel. A bypass reports the sign perfectly. Neither option changes the signal. Our inference target is the future sign alone, so we marginalize the channel state. A decision maker trying to diagnose the channel would face a different problem.

Write $b=P(S_2=+,U_2=0\mid r)$ for a missed positive and $n=P(S_2=-\mid r)$ for a negative sign, given the two earlier records $r$. An ordinary alarm identifies the sign. Ordinary silence leaves masses $b$ and $n$ to distinguish. The bypass therefore adds $(b+n)h(b/(b+n))$ nats of information about the sign, where $h$ is binary entropy in natural units. The contribution is zero when silence is impossible.

Let $\beta$ be the log preference odds of an alarm over silence, shared by both instruments. The bypass raises the chance of an alarm by $b$, so the common log normalizer cancels in [@eq:efe]. Give the bypass prior odds $\exp(-c)$ against the ordinary link. At unit policy precision, [@eq:policy] gives the posterior log odds

$$
L(\beta) = (b+n)h\!\left(\frac{b}{b+n}\right) + \beta b - c .
$$ {#eq:readout_odds}

The posterior favors the bypass for $L>0$. If $b>0$, the line crosses zero exactly once. If $b=0$, the instruments agree on every outcome with positive mass, and only the prior odds remain. We can now ask which scientific conclusions survive replacing the continuous signal with a sign chain.

Use the alarm and silence history above. Set $c=1/2$ and $\beta=\ln 2$, so an alarm receives twice the preference weight of silence. The preference lies between the two crossings in @fig:readout_choice. The continuous model favors the bypass and the sign chain favors the ordinary link. Both margins are small. The reversal matters because a comparison of the report likelihoods alone would have found exact agreement.

![Posterior log odds of choosing the bypass after an alarm followed by silence. Open circles mark indifference. Filled circles compare the two forecasts at the same preference. The dotted line fixes the preference odds at two to one.](../../output/figures/gnn_atlas_readout.png){#fig:readout_choice width=98%}

## When does changing a sensor or a preference alter a belief? {#sec:homeward_support}

**When do two observation models give the same posterior?** A single successful comparison of state estimates can miss a difference in the sensor models. Let $p$ be a common prior on finitely many states. For one observed cue, write $a_s$ and $b_s$ for its likelihoods under the two models. Assume both normalizers $Z_a=\sum_s p_s a_s$ and $Z_b=\sum_s p_s b_s$ are positive. The posterior vectors satisfy

$$
q_a=q_b \quad\Longleftrightarrow\quad
b_s=(Z_b/Z_a) a_s \quad\text{for every }s\text{ with }p_s>0 .
$$ {#eq:homeward_support}

To see this, equate $p_s a_s/Z_a$ and $p_s b_s/Z_b$ and cancel $p_s$ on its support. Conversely, substitution gives equality there and both posteriors vanish elsewhere. The normalizers may differ. At the exact posterior this changes variational free energy by $\ln(Z_a/Z_b)$ nats when switching from model $a$ to model $b$.

The Homeward river model illustrates the support restriction in [@eq:homeward_support]. Its two initially possible cells have prior masses $3/4$ and $1/4$. For cue $1$, the reference likelihoods are $9/16$ and $3/32$. An agent with uninformative odor uses $3/16$ and $1/32$. Both agents infer $(18/19,1/19)$, yet the evidence falls from $57/128$ to $19/128$ and the free energy rises by $\ln 3$.

Now fix the cue sequence $(1,4,4,0,5,4,4,4,11,7)$ and take the upstream action between observations. The exact filters in `tests/export/test_geo_infer_cascadia.py` agree through step $8$, counting from zero. At step $9$ the prior first reaches cell $9$. For the observed cue, the second likelihood is twice the first there and one third of it in the other contributing cells. The posterior mass on cell $9$ is $7/2612893$ in the reference model and $7/435488$ under uninformative odor. The comparison conditions on a prescribed sequence. It tests filtering independently of how the actions were chosen.

**How much does a change in preference cost?** Consider the two agents in `input/gnn_files/continuous/joint_gaussian_agents.md`.
Keep their controls fixed. Stack the states in time order, with forecast
$r=N(m,P)$ and observation channel $A$ given by $Y=HX+\epsilon$,
$\epsilon\sim N(0,R)$ independent of $X$. The model supplies the record
and dynamics. A separate experiment supplies a preference $c_d=N(d,V)$.
Assume $P,R,V$ are positive definite. The matrix $H$ may be rectangular
or rank deficient. Use Lebesgue densities and natural logarithms.

The posterior minimises [@eq:vfe] for the recorded trajectory.
To score a future trajectory, treat the whole path as one variable in
the factorisation $q(dx)A(dy\mid x)$. With $D$ denoting KL divergence,
$Aq$ the output law and $h$ differential entropy, the continuous
counterpart of [@eq:gfe_future] is

$$
J_d(q)=D(q\Vert r)+D(Aq\Vert c_d)+h(\epsilon).
$$ {#eq:path_term}

At the forecast $q=r$ this is the risk plus ambiguity form of EFE
for the joint observation. The joint risk retains dependence between
times. We vary $q$ over path laws with finite second moments and finite
displayed divergences, without additional transition constraints.

For a Gaussian trial $N(u,S)$ write $U=HSH^\top+R$ and
$K=P^{-1}+H^\top V^{-1}H$. The terms in $2J_d$ that depend on $S$
are $\operatorname{tr}(KS)-\log\det S-\log\det U$. Differentiation in
the mean and covariance gives

$$
Ku_d=P^{-1}m+H^\top V^{-1}d,\qquad
S^{-1}+H^\top U^{-1}H=K .
$$ {#eq:path_optimum}

To construct $S$, choose square $B,C$ with $B^\top K B=I$ and $CC^\top=R$.
Put $S=BTB^\top$. In the right singular basis of $C^{-1}HB$, take $T$
diagonal. For each squared singular value $\lambda$, including zeros
on the null space, the covariance equation reduces to
$1=1/t+\lambda/(1+\lambda t)$. Its unique positive root is
$t=1+\lambda/(1/2+\sqrt{1/4+\lambda^2})$.

Why does this solve the larger problem? Let $b_d=N(u_d,S)$ and
$E_d(q)=J_d(q)-J_d(b_d)$. Then

$$
E_d(q)=D(q\Vert b_d)+D(Aq\Vert Ab_d).
$$ {#eq:path_excess}

Subtract the right side from the left. Expanding the divergences leaves
the difference between expectations under $q$ and $b_d$ of
$\log(b_d/r)(x)+\mathbb E[\log(Ab_d/c_d)(Y)\mid X=x]$.
This polynomial in $x-u_d$ has zero linear and quadratic coefficients
by [@eq:path_optimum]. It is constant, proving [@eq:path_excess].
The state divergence establishes uniqueness even among non-Gaussian laws.

Change the preference mean by $\delta$ with $V$ fixed. The optimum mean
moves by $\Delta=K^{-1}H^\top V^{-1}\delta$ and its covariance stays
fixed. Retaining the old optimum costs

$$
\begin{aligned}
\rho=E_{d+\delta}(b_d)
 &=\tfrac{1}{2}\Delta^\top K\Delta\\
 &=\tfrac{1}{2}\delta^\top[V^{-1}-(V+HPH^\top)^{-1}]\delta\\
 &\le D(c_d\Vert c_{d+\delta}).
\end{aligned}
$$ {#eq:path_regret}

The first equality uses [@eq:path_excess] for two equal-covariance
Gaussian pairs. The second follows by the matrix inversion lemma.
The cost is independent of $R$ and vanishes precisely when
$H^\top V^{-1}\delta=0$. For an approximate belief of mean $w$,
centering both divergences in [@eq:path_excess] separates the mean
term $\tfrac{1}{2}(w-u_d)^\top K(w-u_d)$ from a nonnegative remainder
independent of $d$. Applying the reverse triangle inequality to the
resulting norm gives

$$
\left|\sqrt{E_{d+\delta}(q)}-\sqrt{E_d(q)}\right|\le\sqrt{\rho}.
$$ {#eq:path_shift_bound}

The worked calculation in `examples/gaussian_paths/compare.py` constructs
the full path covariance from the independent innovations. The independent
checks in `tests/gnn/test_gaussian_paths.py` compare conditioning with a
recursive filter, optimise a correlated example numerically and integrate
a non-Gaussian competitor by quadrature. They include a preference change
that leaves the optimal belief unchanged.

## Where the example library exercises each backend

GNN ships a curated corpus of model families that exercise the language across the difficulty gradient from minimal parser fixtures to full multi-agent and scaling studies. The manifest registers 9 families (basics, discrete, continuous, hierarchical, multiagent, precision, structured, gridworld, scaling-study) across 9 target directories, and `input/gnn_files` holds 12 corpus directories containing 40 concrete example models. The three sets are not coextensive, and the manuscript does not treat them as one. Registered in no family: `input/gnn_files/learning`, `input/gnn_files/recursive`, `input/gnn_files/thrml` (3 of the 12 corpus directories), covered in [@sec:limitations_next_steps]. Registered but outside the scanned tree: none, because all 9 target directories are themselves `input/gnn_files` corpus directories. Each family declares the simulation frameworks it is meant to drive, which is what lets the same text model fan out across the executable-model leg of the Triple Play [@gnn2023]. The families and their declared frameworks are enumerated below.

The exemplar corpus partitions cleanly by model kind, and the partition is itself a token: 30 of the 40 example specifications are discrete-state — the discrete categorical kind and its composed variants — and 10 are continuous linear-Gaussian specifications in the continuous family folder. The cold-start index `input/gnn_files/INDEX.md` catalogues every exemplar with its kind, its task folder, and a suggested reading order, and is the fastest surface for a reader who wants to move from this prose to a runnable file of a given kind.

Families that declare a capability axis (the continuous family declares the continuous-render axis) carry a backend split in [@tbl:model_families] generated directly from the registry's declared capability flags. This avoids a manually copied registry table; actual model admission still depends on the full parameter and composition checks recorded by the renderer. The generated flags describe declared capability, while current-run receipts record which selected backends were actually attempted, unsupported, skipped, or failed. The profiled cross-framework reference uses the continuous family, so it does not establish categorical coverage across the registry ([@tbl:framework_capability] is the per-kind key).

| Family | Frameworks | Description |
|---|---|---|
| `basics` | pymdp | Minimal perception fixtures used for parser and validator smoke coverage. |
| `discrete` | pymdp, jax | Discrete POMDP, passive HMM filtering and episodic contingent T-maze fixtures. |
| `continuous` | rxinfer, jax, pytorch, numpyro, stan, ngclearn | Continuous-state linear-Gaussian fixtures (F/H/Q/R + Gaussian prior; continuous_navigation closes the loop on beliefs; ngc-learn LGSSM exemplar for the ngclearn backend). Native on RxInfer.jl, JAX, PyTorch, NumPyro, Stan, cpomdp, ngc-learn; reported unsupported (not failed) on PyMDP, ActiveInference.jl, DisCoPy, bnlearn, THRML. |
| `hierarchical` | jax | Declared block-reset hierarchy and approximate 10/100-clock soft-message controller fixtures. |
| `multiagent` | rxinfer | Multi-agent coordination and swarm fixtures. |
| `precision` | pymdp | Precision weighting and curiosity-driven fixtures. |
| `structured` | pymdp | Structured factor graph and posterior fixtures. |
| `gridworld` | pymdp, rxinfer, activeinference_jl | Gridworld POMDP fixture used for cross-framework acceptance checks. |
| `scaling-study` | pymdp | PyMDP scaling-study fixtures, sampled conservatively for acceptance. |
: Model families declared in `input/model_family_manifest.json` with the simulation frameworks each family targets and a generated description. The *Frameworks* column is the family's declared targets, verbatim from the manifest; the capability splits appended to some descriptions are generated from `src/gnn/render/framework_registry.py` flags, not authored in the manifest, so they cannot disagree with the registry. Read with [@tbl:backend_registry] (what each backend is) and [@fig:family_matrix] (the same coverage as a matrix). {#tbl:model_families}

The family-by-framework structure is shown in @fig:family_matrix, which renders the coverage matrix directly from the family registry rather than from a hand-maintained table.

![Model-family coverage across the registered rendering backends: one row per family from `input/model_family_manifest.json`, one column per backend from `src/gnn/render/framework_registry.py`, and a red cell wherever the family declares that backend in its `frameworks` field. The right-hand count states how many backends each family declares; the grid is deliberately sparse — most families declare a single backend, and only continuous, discrete, and gridworld declare several. Read it as declared intent, not as profiled outcomes: the gates described below supply the outcomes. The matrix is generated from the two registries at commit `eb977d6e6`.](../../output/figures/gnn_family_framework_matrix.png){#fig:family_matrix width=85%}

These families are not illustrative prose: they are the inputs over which the parser, the type checker, and the cross-framework code generators are exercised, and they are the substrate for the reliability gates described next.

## Testing semantic fidelity and numerical agreement

Two command-defined gates check distinct parts of GNN's shared-source contract on selected family fixtures. Both live under `scripts/` and use the family manifest described above. Their actual source-bound command receipts determine the scope and outcome of verification; the presence of a gate is not itself a passing result.

The semantic-fidelity gate, `scripts/run_semantic_fidelity_gate.py`, checks parse–serialize–parse preservation using the versioned `gnn_semantic_contract_v2` contract. It compares model identity, variables, edges, parameter names, shapes, values and metadata, equations, timing, and ontology mappings; the default strict round trip is JSON. Parameter values and their axis order contribute to the contract hash, so changing values without changing shape changes the hash. The digest binds the represented contract; it does not prove that extraction was correct, that generated inference implements the intended mathematics [@dacosta2020], or that independent numerical executions agree. The gate reports scoped fidelity per selected model and format.

A separate numerical witness foundation independently reads a deliberately restricted source subset without importing the production parser or renderer. For a small asymmetric categorical model, exhaustive latent-path enumeration distinguishes filtering on each observation prefix from smoothing on the complete sequence; actual bnlearn filtering is compared with the former. For a passive linear-Gaussian model with rectangular observations, nonzero means and correlated covariances, an independent joint-Gaussian construction conditions each observation prefix and is compared with every posterior mean and full covariance from the generated JAX filter. The first observation uses the declared prior without an extra prediction. Exact source bytes, variable and axis identities, conditioning horizons, numerical precision and quantity-specific tolerances remain explicit. Counterexamples change source identity, orientation, transition/action timing, conditioning, initial prediction, covariance or precision. These finite, source-bound comparisons do not establish universal extraction or backend equivalence, planning correctness or a new Lean proof; formal evidence remains separately scoped.

The replayable `gnn-semantic-witness-v2` receipt retains the exact source, native result and generated-program bytes together with the independently reconstructed reference and per-quantity outcomes. The `gnn witness` interface rebuilds the entire receipt before accepting a passing numerical outcome; saved arrays or a prior verdict cannot replace this reconstruction. FEP_Formal independently replays the same restricted cases with forward Bayes and recursive Kalman/Joseph updates, using different algorithms from finite path enumeration and joint-Gaussian conditioning. Separate Lean checks establish finite-weight normalization and scalar measurement/covariance identities under their explicit assumptions. These scalar laws are a structural analogue of the multidimensional Gaussian fixture, not a proof of its parser, runner or complete translation. Numerical agreement, source custody, actual program execution and formal compilation remain separate evidence planes.

An additional `gnn-semantic-witness-v3` contract admits two independent stationary passive Gaussian agents. It reconstructs their authored source independently, builds the joint block-diagonal Gaussian model and conditions observation prefixes, while retaining complete native JAX child records and their within-agent covariance matrices. A separate FEP adapter checks those same authored inputs and native records with recursive Kalman/Joseph updates. The cross-agent zero covariance is a consequence of the declared product model, not a measured native joint covariance. Separate finite post-evidence product-weight laws and false-claim controls establish their stated algebraic premises; they do not prove Gaussian conditioning, a parser or generated execution. Coupling, shared noise, control and unsupported source or conditioning contracts refuse explicitly.

The generated website exposes reported outcomes through offline status/text filters, posterior and covariance-variance traces, and residual views, with full tables and raw receipts available alongside them. Per-agent selectors and full covariance tables expose retained component results; separate cards show the independent FEP comparisons and finite compiler controls with their stated scope. Changing a display control does not rerun a numerical reference or a proof compiler. Missing or incompatible evidence remains unavailable or refused; an informative visualization cannot strengthen its underlying scientific claim.

The cross-framework reliability gate, `scripts/run_cross_framework_reliability.py`, takes a single GNN model and renders it across multiple simulation backends, then checks that the resulting executable models agree on the structure they were generated from. The reference comparison runs on the continuous family across RxInfer.jl, JAX, PyTorch, NumPyro — 4 independent Active Inference engines spanning the Python and Julia ecosystems [@heins2022]. The family declares 6 backends (RxInfer.jl, JAX, PyTorch, NumPyro, Stan, ngc-learn); Stan, ngc-learn is declared but not among the 7 frameworks the gate profiles, so it is excluded from the comparison. Because the same source model drives all 4 renderings, source identity helps investigate disagreement. The gate compares shared matrix shapes, trace lengths, timesteps, and reported seeds, recording absent comparable fields separately. These checks do not establish numerical equivalence: a mismatch may arise from extraction, code generation, runtime or toolchain behavior, inference mode, dtype, or a backend defect. Numerical comparisons require compatible models and inference semantics, explicit tolerances, and source-bound numerical witnesses.

Both gates are stated here as commands you can run, not as asserted pass counts. The manuscript deliberately does not quote a fixed number of passing checks: an authoritative result is a retained command receipt bound to its source revision, selected corpus, environment, and artifacts, and binding a frozen count into prose would invite exactly the drift the auto-injection contract exists to prevent.

A third interchange check extends the same discipline across repositories: `scripts/run_geo_interchange_checks.py` validates the committed pin in `.github/gnn-pair.json` against a selected GEO-INFER checkout and replays exported GNN artifacts — the tracked gridworld, a compiled H3 stay/diffuse model, a rectangular Gaussian, and an explicit factored fixture — inside the GEO environment, writing its receipts even on failure. Like the gates above it is stated as a command, not as a pass count, and its pinned pair (`ActiveInferenceInstitute/GEO_INFER` at a recorded revision) is what makes "interchange" a checkable claim rather than a promise.

## Keeping generated commentary separate from source

The LLM analysis step retains exact UTF-8 source parts, task identities, native responses and resumable checkpoints. Its opt-in `joint_source` mode makes a final request containing the original source and all ordered fragment answers for each multipart task; `part_evidence` instead supplies derived answers and source identities. The latter mode does not present the original source jointly, and neither silently substitutes for the other. Every submitted source block, task and output reserve must fit the selected model's context; `joint_source` additionally requires the complete original to fit its final request. Exact source, request, response and dependency hashes bind cache and resume; incomplete or nonterminal native outputs remain unfinished.

Context admission is limited to reviewed Ollama GGUF runtime contracts. It binds the exact model digest, advertised and loaded capacity, request messages, native usage and declared output reserve, with explicit no-shortening controls and overflow refusal. This is admission under a reviewed provider contract, not an independent tokenizer or attention measurement. A retained explicit `qwen3-coder:30b` profile checks controlled cross-part fact recovery and a resume with no new generations; they do not establish general scientific interpretation, arbitrarily large source coverage or another model's completion quality. The website presents retained evidence without strengthening those claims.

## What repository counts measure

The repository's scale is itself evidence of the surface that the gates and pipeline cover, and it is reported in @fig:repo_metrics directly from the tracked files at commit `eb977d6e6`.

![Repository-scale counts on a logarithmic axis: pipeline steps, model families, registered backends, render-target execution adapters, Model Context Protocol tools, source packages, test files, example models, and documentation files. Every bar is annotated with its exact value, and every value is a producer token read from `output/data/manuscript_variables.json` at commit `eb977d6e6` — the same token map that substitutes the prose counts. The figure-freshness suite binds the committed image digest and its recorded producer inputs and counts; semantic content and visual correctness require their own review. The two backend bars are deliberately distinct: *registered backends* (12) counts render targets, *render-target adapters* (12) counts the render-target subset with implemented Step 12 execution adapters. It excludes the separate execution-only Lean bridge and is not a count of observed native runs. Read the chart as the scale of the surface the pipeline maintains, not as a quality measure.](../../output/figures/gnn_repo_metrics.png){#fig:repo_metrics width=80%}

The test suite comprises 804 test files containing 8209 test functions, exercising a source base of 837 Python files across 45 packages (250637 lines of source). The pipeline's step modules — the thin orchestrators named in [@tbl:pipeline_steps] — number 25, one per numbered step. The Model Context Protocol surface — which exposes GNN's capabilities to external agents and tools — provides 165 tools across 36 modules. The pipeline itself runs as 25 steps (0–24), and 13 figure artifacts from the rendering of figures, models, and reports are committed under `output/`, of which 13 are the manuscript's own.

## How to qualify a scientific claim

A claim is manuscript-ready only when it is bound to a verifiable artifact. Concretely, every claim in this manuscript must rest on one of four support types:

- A retained passing test or validator command receipt, bound to the source revision, selected inputs, environment, and artifacts — for example a scoped execution of the semantic-fidelity or cross-framework gates above.
- A generated output produced by a deterministic producer, such as the figures rendered from the family and repository scans, or the token values emitted by the manuscript-variable producer that backs every number on this page.
- A source ledger, manifest, or configuration file that fixes a declared value or capability; actual execution still requires its own result receipt.
- A resolved entry in `references.bib` for any external-literature claim [@friston2010; @parr2022].

The pipeline records its own evidence trail under `output/`. The run-level summary is written to `output/PIPELINE_REPORT.md`, and the per-step execution record — including which steps ran, their status, and their artifacts — is captured in `output/00_pipeline_summary`. Readers should use those current-run records and their identity bindings to assess actual pipeline outcomes. Repository counts and declared capability tokens describe the source surface and do not by themselves establish native execution or scientific correctness. When a value would otherwise need a literal number with no producer behind it, the discipline is to omit the number rather than to hard-code it.
