```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-0-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# Abstract {#sec:abstract}

A sensor reports a change in position. Did the object move, or did the sensor drift? A model that attributes both effects to one hidden variable can fit a reading while giving a misleading account of its cause. Sharing the model therefore requires a precise record of what changes over time, what the instrument measures and what the analyst conditions on.

Generalized Notation Notation (GNN) expresses generative models in structured text. We describe a common state-space interpretation and work through two examples from the model library. A binary sensor illustrates how a likelihood and a prior determine the posterior by exact enumeration. A damped oscillator with correlated noise shows how temporal evolution can distinguish position from an unobserved sensor bias. We derive a shared Bayesian update, calculate its finite and Gaussian forms, and separate the assumptions needed for prediction, estimation and action. We then distinguish variational, expected and generalized free energy by the variables each functional takes as arguments.

Three experiments extend the analysis beyond direct readings. We derive the posterior moments when a silent detector might have failed or measured a value below threshold. We then find the correlation at which two different instruments reveal more about the sign of a continuous state than two readings from the more accurate instrument. Finally, two forecasts that agree on the probability of the same reports lead to opposite choices between an ordinary sensor link and a reliable bypass.

The implementation connects these specifications to diagrams, generated programs and run records. We examine 40 examples across 9 model families and distinguish the 12 registered renderers from the 12 targets with execution adapters. The examples supply independently checkable mathematical results. Claims about a particular implementation additionally require evidence of the model, algorithm and runtime used.

![From a model file to an inspectable run. The 25 pipeline steps are grouped by purpose at source revision `c6d4efb5a`.](../../output/figures/gnn_graphical_abstract.png){#fig:graphical_abstract width=100%}

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-0-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-1-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# What a state-space specification must preserve {#sec:introduction}

## When two explanations predict the same reading

Suppose a sensor measures the sum of position and bias. Replacing one unit of position with one unit of bias leaves the predicted reading unchanged. Adding a velocity channel can still leave an ambiguity if the same bias enters both instruments. Knowing how position, velocity and bias evolve makes a different experiment possible. Record another sample and ask whether the two explanations continue to predict the same outputs. The answer depends on the transition law and the observation law together [@kalman1963].

This is a modelling question before it is a question about software. A diagram can reveal a missing dependency. A table can distinguish conditional probabilities from linear gains. A program has to implement both the intended temporal order and the treatment of noise. A reader comparing the three needs a way to trace each assumption to a common source. Generalized Notation Notation (GNN) was introduced for this purpose in Active Inference, with linguistic, visual and executable views called the Triple Play [@gnn2023]. We develop the state-space interpretation of that proposal and examine the evidence required for the views to agree.

## From latent processes to decisions

A hidden Markov model for a sequence of symbols and a linear model of a moving object pose the same filtering question. Given the observations available now, what should we believe about the current state? A finite sum answers the first question. Propagating means and covariances suffices in the linear-Gaussian case [@rabiner1989; @kalman1960; @sarkka2023]. Both models can describe processes that the observer cannot influence.

An input changes the question again. Given a prescribed input sequence, we can predict the observations an experiment should produce. To choose the inputs, a decision maker also needs an objective and a statement of which observations will be available at each choice. A partially observable Markov decision process (POMDP) makes those choices explicit through actions, dynamics, observations and a reward criterion [@kaelbling1998]. Active Inference can use preferences over outcomes and the value of information to assess policies [@dacosta2020; @parr2022]. The same transition and observation arrays can consequently support different experiments. Storing the arrays alone does not identify which experiment ran.

## How notation, graphs and programs divide the work

Factor graphs make the local factors of a joint law explicit and support computations such as the forward and backward passes on a chain [@kschischang2001]. Probabilistic programming languages such as Stan provide a way to express a density and perform inference [@carpenter2017]. GNN records named variables, their shapes, dependencies, parameter values and time conventions in a reviewable document. A backend can use this information to construct a factor graph or a program. Determining which factorisation, approximation and numerical conventions survived the translation requires additional checks.

For example, a categorical observation matrix and a continuous observation operator can both have two rows. In the first case a column distributes probability over exclusive outcomes. In the second, both channels can return values at the same instant. The distinction determines which sums must equal one, what the rows mean and what a valid test should compare. A common vocabulary is useful precisely because it lets us state these differences.

The oscillator illustrates what can be read directly from a specification. These declarations come from its `StateSpaceBlock`.

```text
x[3,1,type=float]
y[2,1,type=float]
H[2,3,type=float]
```

The rectangular map has room to combine several coordinates into each reading. It cannot recover a general three-coordinate state from one pair of noiseless outputs. The next step is to inspect `InitialParameterization` for the actual coefficients and `Time` for when the next sample arrives. That information makes the rank calculation in [@sec:system_context] possible.

## Contributions and routes through the evidence

We connect the two sensor examples to a single filtering identity in [@sec:system_context]. The examples lead to different diagnostics, including axis order, covariance propagation and observability. The discussion of action separately identifies the arguments of variational, expected and generalized free energy. The symbol tables in [@sec:symbols_glossary] distinguish repeated names across model families.

For implementers, [@sec:methods] follows the written model through the 25 pipeline steps, including backend selection and the limits of automated translation. [@sec:artifacts_evidence] and [@sec:reproducibility] distinguish source identity, preserved semantics and numerical agreement. [@sec:limitations_next_steps] proposes tests for richer dynamics. The supplement [@sec:atlas] gives independent calculations for the opening figures so that readers can check the scientific argument without running a simulation framework.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-1-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-2-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# State-space laws, Bayesian inference and control {#sec:system_context}

## What the model declares and what the analyst asks

Let $z_t$ denote a latent state and $y_t$ a reading. A probability law $\mu_1$ describes the state at the first sample. A transition kernel $K_t$ assigns a distribution over the next state to each current state and, when present, input $u_t$. An observation kernel $L_t$ assigns a distribution over readings to the state. For inputs fixed in advance and observations conditionally independent given the state trajectory, a first-order model has joint law

$$
\mathcal P(dz_{1:T},dy_{1:T}\mid u_{1:T-1})
= \mu_1(dz_1)
\prod_{t=1}^{T} L_t(dy_t\mid z_t)
\prod_{t=1}^{T-1} K_t(dz_{t+1}\mid z_t,u_t).
$$ {#eq:state_space}

Omit the input argument for passive dynamics. At a single time the transition product is empty. For feedback, insert an action law conditional on the available history after each observation. Conditioning the resulting joint distribution on all realised actions can convey information about earlier readings. It generally differs from prescribing those actions in advance.

In GNN, `StateSpaceBlock` names variables and their dimensions. `Connections` records dependencies, `InitialParameterization` supplies values and `Time` declares the clock. An edge alone specifies neither a conditional density nor a message update. The model kind gives the declared arrays their interpretation. [@eq:state_space] is a mathematical framework for comparing those interpretations. The implementation accepts specific parameterisations, listed in [@tbl:model_kinds]. A general probability kernel in a paper does not automatically give a backend a sampler.

## Prediction, filtering and smoothing on one time axis

Write $\ell_t(y\mid z)$ for the observation mass or density relative to a specified reference measure. Let $\mu^-_1=\mu_1$, with no transition before the first reading. The following recursion first incorporates the reading and then predicts the next state [@sarkka2023, ch. 6].

$$
\begin{aligned}
Z_t &= \int \ell_t(y_t\mid z)\,\mu_t^-(dz),\\
\mu_t^+(dz) &= \ell_t(y_t\mid z)\,\mu_t^-(dz)/Z_t,\\
\mu_{t+1}^-(B) &= \int K_t(B\mid z,u_t)\,\mu_t^+(dz).
\end{aligned}
$$ {#eq:filter}

Here $B$ is a measurable set, and the update requires $0<Z_t<\infty$. If a finite sensor assigns zero probability to the observed event, silently replacing its posterior with a uniform law would conceal an incompatibility. A continuous $Z_t$ is a predictive density. It can exceed one and changes under rescaling of the observation units. To compare log scores, use a common reference measure and account for changes of variables.

Filtering conditions on the prefix $y_{1:t}$. Smoothing uses later observations as well. If the second reading helps distinguish bias from position, the smoothed estimate of the first position can differ from the first filtered estimate, even with exact arithmetic [@rauch1965]. A comparison of two programs should therefore specify the time of the state, the last observation available and whether the reported quantity is a marginal or an entire path.

## How declarations determine model kinds {#sec:model_kinds}

The categorical vocabulary includes `A`, `B`, `C`, `D` and optional `E`. A linear-Gaussian model declares `F`, `H`, `Q`, `R`, `prior_mean` and `prior_cov`. Per-agent and per-level names express additional structure. A structural wrapper can describe interfaces without providing a complete law. [@tbl:gnn_constructs] relates these declarations to the written sections.

The pipeline classifies each parsed specification structurally, and it does so from typed fields alone: the raw `## GNNSection` value, the declared matrix-key patterns, explicit agent counts, and explicit `## ModelParameters` keys. The classifier (`detect_model_kind` in `src/gnn/render/pomdp_contract.py`) resolves kinds in a fixed precedence order — multi-agent, then hybrid, then hierarchical, then continuous, then nonstationary, then learning, then factored, then structural, then the flat single-factor case. This single-winner interface identifies the most specific kind; composition-aware dispatch consults the complete `detect_model_kinds` set to admit or refuse the whole declared composition. Two properties of this classification matter for everything downstream. First, it is structural, not textual: prose in a model name or annotation never changes how a model renders, so a passing mention of "Dirichlet" in free text cannot reroute a specification into the parameter-learning kind. Second, it is computed from the parsed specification, not asserted by the author: the same file classifies the same way on every machine, which is what lets rendering and execution behavior be stated per kind rather than per file. The taxonomy, its notation blocks, exemplar folder, and rendering and execution reach per kind are enumerated in [@tbl:model_kinds]. Registry flags do not establish runtime availability; execution receipts do.

| Model kind | Notation block | Exemplar folder | Renderer(s) | Executor(s) |
|---|---|---|---|---|
| Discrete categorical | `A`/`B`/`C`/`D`[/`E`] (column-stochastic `B` slices) | `input/gnn_files/discrete/` | PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, THRML | PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, THRML |
| Continuous linear-Gaussian | `F`/`H`/`Q`/`R` + priors (optional closed-loop pair) | `input/gnn_files/continuous/` | RxInfer.jl, JAX, PyTorch, NumPyro, Stan, cpomdp, ngc-learn | RxInfer.jl, JAX, PyTorch, NumPyro, Stan, cpomdp, ngc-learn |
| Multi-agent | `nr_agents` + per-agent categorical or linear-Gaussian parameters | `input/gnn_files/multiagent/` | Model/backend dependent composition | Model/backend dependent; explicit acceptance required |
| Recursive | — | `input/gnn_files/recursive/` | — | — |
: The model kinds the pipeline represents and executes, one row per kind. Notation blocks are the parameterization each kind declares; exemplar folders are the committed corpus under `input/gnn_files/`. Renderer(s)/Executor(s) cells are generated from the registry flags (see [@tbl:framework_capability]): the two parameterization rows carry their own flag sets, excluding continuous-only targets from categorical coverage. These flags do not establish universal multi-agent support: THRML accepts independent categorical components, and coupled models require a backend-specific representation and acceptance evidence. Native independent linear-Gaussian agent exemplars are verified on JAX and RxInfer in the v4 acceptance ledger; `recursive/` is reserved for bounded `--autonomous` proposal-loop runs and holds no committed models. {#tbl:model_kinds}

### Continuous states observed at discrete times

A file whose `StateSpaceBlock` declares `F`, `H`, `Q`, `R` together with `prior_mean` and `prior_cov` denotes a continuous-state linear-Gaussian state-space model stepped in discrete time: a Gaussian latent state $x_t \in \mathbb{R}^n$ evolves linearly, and a Gaussian observation $y_t \in \mathbb{R}^m$ reads it out linearly.

$$
x_1 \sim \mathcal{N}(\mu_0,\, \Sigma_0), \qquad x_t = F\, x_{t-1} + u_{t-1} + w_t, \qquad w_t \sim \mathcal{N}(0,\, Q)
$$ {#eq:lgssm_state}

$$
y_t = H\, x_t + v_t, \qquad v_t \sim \mathcal{N}(0,\, R)
$$ {#eq:lgssm_obs}

The model takes $w_t$ and $v_t$ independent across time and between the two processes, and independent of the initial state. Entries within a noise vector can be correlated. The passive case has $u_t=0$. The additive input above is in state coordinates. An actuator described in other units would require an explicit map into those coordinates.

In the oscillator example, `input/gnn_files/continuous/damped_oscillator_bias.md`, the components of $x$ are position, velocity and sensor bias. The sampling interval in the source defines a discrete transition. A continuous state space does not imply continuous time. Write $h$ for the sample interval, $k$ for restoring acceleration per unit displacement, $c$ for damping per unit velocity and $\rho$ for the bias persistence per sample. The readout and the Euler transition are

$$
H=\begin{pmatrix}1&0&1\\0&1&1/2\end{pmatrix},\qquad
F=\begin{pmatrix}1&h&0\\-hk&1-hc&0\\0&0&\rho\end{pmatrix}.
$$ {#eq:oscillator}

The coefficients convert each coordinate to its channel's units. In particular, the second sensor's bias coefficient converts a bias increment into a velocity readout. `Q` describes variability in the next state and `R` describes variability in the measurement. Dropping the off-diagonal entries changes their joint laws while preserving every marginal variance.

### How one reading reshapes uncertainty

Let $(m,P)$ be the predicted mean and covariance. At the first reading these are `prior_mean` and `prior_cov`. The observation has covariance $S$ and its cross-covariance with the state is $PH^\top$. Gaussian conditioning specialises [@eq:filter] to the Kalman update [@kalman1960; @sarkka2023].

$$
\begin{aligned}
S &= HPH^\top+R, & KS &= PH^\top,\\
m^+ &= m+K(y-Hm), & U &= I-KH,\\
P^+ &= UPU^\top+KRK^\top,\\
m^-_{\rm next} &= Fm^++u, & P^-_{\rm next} &= FP^+F^\top+Q .
\end{aligned}
$$ {#eq:gaussian_update}

Here $K$ denotes a gain matrix, distinct from the transition kernel $K_t$. Solve the linear system with $S$ when it is positive definite. The covariance expression follows by writing the estimation error as $U(x-m)-Kv$ and expanding its second moment. This Joseph form preserves the two positive semidefinite contributions explicitly. Singular observations require a separate treatment of their support.

The illustration in [@fig:atlas_landscape] conditions on a chosen reading and marginalises out velocity. The narrow direction of the posterior ellipse reflects an accurate measurement of a sum. The longer direction records the remaining trade-off between its two components. Interpreting a marginal ellipse as a slice at a fixed velocity would remove another source of uncertainty.

### How time makes a hidden direction observable

Write the readout in [@eq:oscillator] as $H=[I\mid b]$, with $b=(1,1/2)^\top$. Every displacement invisible to this readout satisfies $\Delta x_{\rm physical}=-b\,\Delta x_{\rm bias}$. Thus the vector $d=(-b^\top,1)^\top$ spans the null space of $H$. Two initial means separated by $d$ therefore give the same first expected observation. After one transition their difference is $HFd$, which is nonzero. To see why this settles the rank question, any vector annihilated by the stacked matrix $[H^\top,(HF)^\top]^\top$ must first be a multiple of $d$. The second block forces that multiple to vanish.

The first component of $HFd$ is $\rho-1-h/2$. The bias decays while the initial velocity difference moves position in the opposite direction to the bias increment. This is finite-horizon observability of the known, noiseless linear system [@kalman1963]. With random disturbances, overlapping likelihoods remain. Full rank alone gives no lower bound on signal relative to noise. For a counterexample to the rank conclusion, replace $F$ by the identity. Every repeated measurement then has the same null direction, even if averaging reduces sensor noise. Observability under a known parameterisation and identification of unknown parameters from data are separate questions.

The kind also carries an optional closed-loop control structure. When a specification declares `goal_mean` ($\mu^\star$, the preferred state) and `control_gain` ($k$, a scalar proportional gain) alongside a control input $u_t$, the rendered model closes the loop on beliefs: the controller steers the filtered posterior mean toward the preferred state.

$$
u_t \;=\; k \,\bigl(\mu^\star - \mu_t\bigr), \qquad \mu_t = \mathbb{E}\!\left[x_t \,\middle|\, y_{1:t}\right]
$$ {#eq:closed_loop}

This is how `input/gnn_files/continuous/continuous_navigation.md` is built: a two-dimensional navigator whose position persists between steps ($F = I$), whose observation is a noisy identity readout of that position, and whose control input pushes the believed position toward `goal_mean` with gain `control_gain`. Examples of passive models include `predictive_coding_agent.md` and `stochastic_dynamics.md` filter without steering. In total the corpus ships 10 continuous linear-Gaussian exemplars in the continuous family folder. Symbolically the kind reuses letters the discrete vocabulary already claims — most prominently `F`, which names the state-transition matrix here and the variational free energy in [@eq:vfe] — and [@sec:symbols_glossary] resolves that collision by scoping each symbol table to its kind.

### Finite states with and without a decision problem

For categorical states, write $a_t$ for a vector of filtered masses. With a fixed action $k$, prediction is $B^{(k)}a_t$. If every step uses the same transition and there is no choice of action, this is the forward recursion of a hidden Markov model [@rabiner1989]. The supplied `hmm_baseline.md` and `markov_chain.md` fixtures are useful for separating observation and transition assumptions. In the binary example on the opening pages only the first observation is conditioned upon. No transition or preference is needed for that calculation.

A decision problem adds admissible actions, an information pattern and a criterion for choosing among them [@kaelbling1998]. For the particular Active Inference convention below, draw an open-loop policy $\pi$ independently of the initial state. Its action at each step selects the corresponding transition slice [@dacosta2020; @smith2022].

$$
P(o_{1:T},s_{1:T},\pi)=P(\pi)\,P(s_1)
\prod_{t=1}^T P(o_t\mid s_t)
\prod_{t=1}^{T-1} P(s_{t+1}\mid s_t,u_t(\pi)).
$$ {#eq:generative_model}

The `A`, `B`, and `D` declarations specify the observation likelihood, controlled transition, and initial-state prior in [@eq:generative_model]. The remaining factor, $P(\pi)$, can be supplied by the optional policy habit vector `E`. The `C` declaration supplies preferences for policy evaluation. The `A` matrix is a column-stochastic map from hidden states to observation outcomes, given in [@eq:likelihood].

$$
P(o_t = i \mid s_t = j) \;=\; A_{ij}, \qquad \sum_i A_{ij} = 1
$$ {#eq:likelihood}

The `B` matrix is the controlled transition dynamics: one column-stochastic slice per action, as in [@eq:transition]. The canonical reading of the tensor is column-stochastic, `B[next_state][previous_state][action]`, matching the convention of the discrete message-passing libraries the pipeline targets [@heins2022]; validation records every declared tensor's detected orientation and can transpose row-stochastic textbook literals on request, as described in [@sec:methods].

$$
P(s_{t+1} = i \mid s_t = j,\, u_t = k) \;=\; B^{(k)}_{ij}, \qquad \sum_i B^{(k)}_{ij} = 1
$$ {#eq:transition}

The `C` vector holds log-preferences over observations, which enter inference as the biased outcome distribution of [@eq:preference]; the `D` vector is the prior over initial hidden states, [@eq:prior].

$$
\tilde{P}(o_t = i) \;=\; \sigma(C)_i \;=\; \frac{\exp C_i}{\sum_j \exp C_j}
$$ {#eq:preference}

$$
P(s_1 = i) \;=\; D_i, \qquad \sum_i D_i = 1
$$ {#eq:prior}

### What is varied, predicted or preferred?

Exact enumeration is available for a small model. With a restricted variational family one may instead choose $Q(s)$ by minimising variational free energy for the observed $o$ [@friston2010; @blei2017]. Expanding the joint density gives complexity minus accuracy.

$$
F[Q] \;=\; \underbrace{D_{\mathrm{KL}}\!\left[\,Q(s) \,\|\, P(s)\,\right]}_{\text{complexity}} \;-\; \underbrace{\mathbb{E}_{Q(s)}\!\left[\ln P(o \mid s)\right]}_{\text{accuracy}}
$$ {#eq:vfe}

Policy evaluation uses the expected free energy of predicted future observations and states. For a decision at time $t$, the contribution $G_\tau(\pi)$ at each future time $\tau$ combines expected information gain and expected log-preference [@dacosta2020]. The horizon score $G(\pi)$ in [@eq:efe] sums those contributions over $\tau=t+1,\ldots,T$.

$$
\begin{aligned}
G_\tau(\pi) &= -\underbrace{\mathbb{E}_{Q(o_\tau,\, s_\tau \mid \pi)}\!\left[\ln Q(s_\tau \mid o_\tau, \pi) - \ln Q(s_\tau \mid \pi)\right]}_{\text{epistemic value}} \\
&\quad - \underbrace{\mathbb{E}_{Q(o_\tau \mid \pi)}\!\left[\ln \tilde{P}(o_\tau)\right]}_{\text{pragmatic value}}, \\
G(\pi) &= \sum_{\tau=t+1}^{T} G_\tau(\pi).
\end{aligned}
$$ {#eq:efe}

In this formulation, the posterior combines the habit prior $E_\pi$ with the score scaled by policy precision $\gamma>0$, using a uniform prior when no habits are specified. The softmax in [@eq:policy] is over candidate policies. A policy specifies future actions, and the policy posterior induces a distribution over the current action $u_t$. The generated factored RxInfer example scores single actions, for which the policy and action indices coincide. Backend receipts identify the inference mode used for each run.

$$
Q(\pi) \;=\; \frac{E_\pi \exp\!\left[-\gamma G(\pi)\right]}{\sum_{\pi'} E_{\pi'} \exp\!\left[-\gamma G(\pi')\right]}
$$ {#eq:policy}

Two choices affect the interpretation of these equations. First, when several observations answer a single question about a fixed target $S$, the information in their joint law is

$$
I(S\,;\,Y_1,Y_2\mid\pi)
=I(S\,;\,Y_1\mid\pi)+I(S\,;\,Y_2\mid Y_1,\pi).
$$ {#eq:joint_gain}

Adding marginal gains as in a sum of separate time scores answers a different question. It can credit one piece of information twice. The conditional term in [@eq:joint_gain] prices only what the second observation adds. Expected log-preferences still add when the preferred joint law factorizes.

Second, for fixed action sequences the first-action probability is $Q(u_t=u)=\sum_{\pi:\,\pi_1=u}Q(\pi)$. Selecting the most probable plan and taking its first action can give a different answer from maximizing this marginal. Section [@sec:sign_plans] exhibits both effects.

The discrete categorical kind is the language's original and most densely exercised target: 30 of the 40 exemplar specifications in the corpus are discrete-state. The discrete family folder holds the kind's core set — from minimal `markov_chain.md` and `hmm_baseline.md` fixtures through epistemic planning (`tmaze_epistemic.md`) and deep planning horizons (`deep_planning_horizon.md`) to the canonical full agent (`actinf_pomdp_agent.md`) — and further categorical fixtures populate the basics, precision, structured, gridworld, and scaling-study corpora. The kind composes upward as well: multiple independent state factors (a factored model), per-level and per-agent matrix declarations ([@sec:structural_variants]), and Dirichlet priors that turn a declared matrix into a learned latent ([@sec:limitations_next_steps]) are all extensions of this same categorical substrate.

Recent work continues to refine how expected-free-energy objectives relate to variational inference and to alternative but equivalent formulations, which is why GNN keeps the objects of [@eq:generative_model] through [@eq:policy] explicit in the notation rather than burying them in backend-specific code [@champion2024reframingEfe;@nuijten2026typeInference;@nuijten2026efePlanningVariational]. A `ModelParameters` section fixes the scalars those objects depend on — factor cardinalities and precision terms — while a `Time` section declares whether the model is static or dynamic and, if dynamic, how the horizon $T$ and its discretization are organized. Because every one of these sections is explicit text, a GNN file is at once human-readable, diffable under version control, and unambiguous to a parser — the property that makes the declared source contract inspectable; numerical replay also depends on the chosen inference and runtime configuration.

### When two future contributions coincide

The Step 10 vocabulary distinguishes `VariationalFreeEnergy` (VFE),
`ExpectedFreeEnergy` (EFE) and `GeneralizedFreeEnergy` (GFE). For fixed
observations with positive evidence, [@eq:vfe] bounds negative log evidence
from above. The prospective score in [@eq:efe] uses predictive beliefs.
A backend that maximizes a negative score must declare its sign, preference
scale and information terms before its output can be compared with that score.

For a finite GFE example following the future risk and ambiguity decomposition of [@parr2019generalised], fix
a policy and a future step. Let $r$ be the predicted state law, $q$ a
candidate state law, $A$ the likelihood and $c$ a preferred outcome law.
Use natural logarithms and assume $q$ has support within that of $r$ and
$Aq$ within that of $c$. The future contribution is

$$
J_{\pi,\tau}(q) = D_{\mathrm{KL}}(q\|r)
 + D_{\mathrm{KL}}(Aq\|c) + \sum_s q(s) H(A_{\cdot s}).
$$ {#eq:gfe_future}

The first term measures state complexity. Risk and ambiguity use the
candidate $q$. At $q=r$, with the same likelihood and preferences, this
contribution equals the corresponding EFE term in [@eq:efe] when the
information term uses the conditional law induced by $r$ and $A$.
The full GFE also combines observed contributions and future contributions
under the policy weights and includes the divergence of those weights from
the policy prior. An ontology annotation identifies the objective. It makes
no assertion that a backend evaluates it.

### Composing agents, levels and factors {#sec:structural_variants}

The remaining kinds are structural compositions of the two parameterization vocabularies above, and the classifier recognizes each by its declared key pattern rather than by convention.

**Multi-agent.** A specification with an explicit agent count greater than one, or with per-agent matrix keys (`A_agent1`, `B_agent1`, `C_agent1`, …), declares a multi-agent model: each agent carries its own categorical vocabulary, and coordination is expressed in the `Connections` section rather than by merging the agents into one joint table. `input/gnn_files/multiagent/stigmergic_swarm.md` is the worked exemplar — three agents coordinating through environmental traces (stigmergy) on a shared grid, with no direct communication between them — alongside `multi_agent_coordination.md` and a compact clustered mean-field acceptance fixture.

**Hierarchical.** Per-level matrix keys (`A_level1`, `B_level1`, `A_level2`, …) declare a multi-level model in which one level's beliefs supply another level's context — `input/gnn_files/hierarchical/hierarchical_pomdp.md` couples a fast lower level to a slow higher level that switches its context, and `temporal_hierarchy.md` develops the same structure over time. These fixtures explicitly declare `block_reset_v1` and `timed_soft_controller_v1`. JAX preserves their block resets and approximate 10/100-clock controller semantics; other backends report these contracts unsupported. Generic hierarchical strategies without these contracts retain their separate capability boundaries.

**Learning and factored.** A specification that declares a Dirichlet prior over one of its matrices (`dirichlet_A`, …) — or declares a learning `## GNNSection` value — is the parameter-learning kind: a matrix becomes a latent variable inferred from observations rather than a fixed table. `input/gnn_files/learning/dirichlet_likelihood_learning.md` is the worked exemplar: its `StateSpaceBlock` still declares `A[3,3]` in the categorical vocabulary, but `A` is a latent variable with prior pseudo-counts declared in `dirichlet_A[3,3]`, and hidden-state inference and likelihood learning run jointly by variational message passing with a mean-field factorization. The file is explicit about what its `InitialParameterization` means — the numeric `A` there is the environment's ground-truth likelihood that the agent never observes and must recover, not the agent's belief — and its annotation records why the Dirichlet prior is identity-biased rather than uniform: a fully uniform prior leaves the column-permutation symmetry unbroken and inference converges to a label-switched optimum. A specification whose `## ModelParameters` declare more than one independent state factor without per-level or per-agent keys is the factored kind, the standard multi-factor categorical POMDP.

**Structural.** A file that declares boundary structure only — a Markov-blanket-style wrapper with neither a categorical `A`/`B`/`C`/`D`[/`E`] parameterization nor a continuous `F`/`H`/`Q`/`R` one — is classified structural and is informational, with no renderable model body: it names interfaces the surrounding system can reason about, and every framework reports it `unsupported` with the reason that it has no renderable form, rather than being forced through a discrete render path that would fail on missing matrices.

**The recursive corpus.** The `input/gnn_files/recursive/` directory is reserved for bounded `--autonomous` proposal-loop runs and holds no committed models; recursion today enters the taxonomy as structure — a level referencing its own kind, as in the hierarchical compositions above — rather than as a separately renderable kind. The corpus directory is part of the tree so that autonomous runs have a bounded, inspectable home, and its emptiness is a fact of the current release rather than an omission of the documentation.

### How to recognise the model in a file

Compare the state declarations in two files. Both models infer a latent state from noisy measurements and use that estimate to guide action. They differ in the space of possible states and in how their parameters encode uncertainty.

**Finite states and categorical readings.** The file `input/gnn_files/discrete/actinf_pomdp_agent.md` specifies one hidden factor with three states, three possible observations and three actions. Its `StateSpaceBlock` gives the likelihood matrix `A[3,3]` and the controlled transitions `B[3,3,3]`. Each action selects a column-stochastic matrix whose rows index the next state. The log preferences `C[3]`, initial belief `D[3]` and habit weights `E[3]` complete the inputs to [@eq:generative_model] through [@eq:policy].

The `Connections` block distinguishes the prior on states (`D>s`) from the prior on policies (`E>π`). The edge `s-A` connects a state to the observation law. Preferences enter through `C>G`, the expected free energy influences policies through `G>π`, and `π>u` connects the policy to the selected action.

**Continuous positions and Gaussian readings.** In `input/gnn_files/continuous/continuous_navigation.md`, the state `x[2,1]` and observation `y[2,1]` are two-dimensional vectors. The dynamics and sensor matrices are identities. Process and measurement noise have covariance matrices $Q=0.05I$ and $R=0.1I$. The initial mean and covariance specify a Gaussian belief centred at the origin. After each observation, the controller applies a gain of $0.3$ to the difference between the goal $(2,2)$ and the updated mean. The declarations thus specify both the filtering problem and the feedback law in [@eq:lgssm_state] through [@eq:closed_loop].

The composed kinds show their structure in their key names. `input/gnn_files/multiagent/stigmergic_swarm.md` declares `A_agent1[4,9]`, `B_agent1[9,9,4]`, `C_agent1[4]`, and `D_agent1[9]`, then repeats the block for each further agent, so the per-agent pattern that the classifier keys on is visible directly in the `StateSpaceBlock`; coordination between the agents is expressed through shared environment variables in `Connections`, not by merging the agents into one joint table. `input/gnn_files/hierarchical/hierarchical_pomdp.md` declares `A_level1[4,4]` and `A_level2[4,2]` with matching per-level transitions and priors — the `block_reset_v1` execution contract preserves those levels and resets through JAX rather than flattening this fixture or routing it through RxInfer.jl. In every case the classification is a mechanical reading of the declared names, which is the property that keeps the taxonomy honest: a file is its kind because of what it declares, not because of where it sits.

### What classification licenses a backend to do

The classification is not an annotation a report displays and forgets; it governs observable pipeline behavior at each stage that touches a model. At the render step, the per-framework receipts group outcomes into three disjoint sets — frameworks processed, frameworks failed, and frameworks unsupported — and the unsupported set is excluded from the success denominator rather than counted against it: a categorical backend facing a continuous model, or any backend facing a structural wrapper, reports a status with a reason and drops out of the rate, so a pipeline run over a mixed-kind corpus neither inflates its failures nor hides its gaps. At the execute step the same discipline applies, with skipped and degraded lanes recorded as explicit statuses. At the analysis and reporting steps, the receipts keep the distinctions legible: a continuous model whose categorical-only lanes report `unsupported` by capability reads differently from a discrete model whose continuous attempt failed, and the per-family acceptance ledger that the model-family gate writes carries those statuses per family, per backend, per step.

The governance runs in the direction the taxonomy promises: classification is computed from the parsed specification's declared fields, and composition-aware adapters must preserve the whole kind set. Source-bound render receipts, execution traces, and acceptance ledgers make their handling of those kinds auditable. A reader auditing any of those artifacts can recompute the classification from the file's declared vocabulary alone — [@tbl:model_kinds] is the key — and expect to match what the pipeline recorded, which is what makes the kind taxonomy a checkable claim rather than a documentation convention.

## Dependencies between processing steps

The pipeline is a fixed sequence of 25 numbered steps, 0–24, each a self-contained stage that consumes the artifacts of its predecessors and writes typed outputs for those that follow. Early steps parse and type-check the GNN text and validate it against the language schema; middle steps render visualizations, export the model to executable backends, and run simulations; later steps perform analysis, reporting, and downstream integration. The declared orchestration prerequisites among the steps form the directed acyclic graph shown in [@fig:pipeline]. The graph records which steps must precede others; artifact receipts separately identify source inputs and produced files, including optional enrichments.

![The 25-step GNN processing pipeline as a directed acyclic graph, arranged in rowwise topological order and colored by execution phase (legend above the nodes). Each node is the thin step orchestrator under `src/gnn/` named in [@tbl:pipeline_steps]; each arrow is a required orchestration prerequisite parsed from the Data Dependency Graph block of `src/gnn/STEP_INDEX.md`, which mirrors the live step registry. Parsing (Step 3) precedes many later steps. Optional artifact enrichments are documented separately and are not shown as required edges. The figure is generated from `src/gnn/STEP_INDEX.md` at commit `c6d4efb5a`; its footer restates the step count, the number of required prerequisites, and the layout rule.](../../output/figures/gnn_pipeline_dag.png){#fig:pipeline width=90%}

The per-step responsibilities are enumerated in [@tbl:pipeline_steps]; each row names a step and the transformation it owns within the 0–24 range.

| Step | Module | Purpose |
|---:|---|---|
| 0 | `0_template.py` | Pipeline template & initialization |
| 1 | `1_setup.py` | Environment setup & UV dependency install |
| 2 | `2_tests.py` | Test suite execution (pytest) |
| 3 | `3_gnn.py` | GNN file discovery & multi-format parsing |
| 4 | `4_model_registry.py` | Model versioning & registry management |
| 5 | `5_type_checker.py` | GNN type validation & resource estimation |
| 6 | `6_validation.py` | Consistency & semantic quality checking |
| 7 | `7_export.py` | Multi-format export (JSON, XML, GraphML, GEXF, Pickle) |
| 8 | `8_visualization.py` | Graph & matrix visualization generation |
| 9 | `9_advanced_viz.py` | Interactive / advanced visualization (Plotly, D3) |
| 10 | `10_ontology.py` | Active Inference ontology processing & validation |
| 11 | `11_render.py` | Code generation for simulation frameworks |
| 12 | `12_execute.py` | Execute rendered simulation scripts |
| 13 | `13_llm.py` | LLM-enhanced analysis & model interpretation |
| 14 | `14_ml_integration.py` | Machine learning integration & model training |
| 15 | `15_audio.py` | Audio sonification generation (SAPF) |
| 16 | `16_analysis.py` | Statistical analysis & cross-simulation aggregation |
| 17 | `17_integration.py` | System integration & cross-module coordination |
| 18 | `18_security.py` | Security validation & generated code scanning |
| 19 | `19_research.py` | Research tools & literature references |
| 20 | `20_website.py` | Static HTML website generation |
| 21 | `21_mcp.py` | Model Context Protocol processing & tool registration |
| 22 | `22_gui.py` | Interactive GNN constructor GUI |
| 23 | `23_report.py` | Comprehensive analysis report generation |
| 24 | `24_intelligent_analysis.py` | AI-powered pipeline analysis & executive reports |
: The pipeline steps with the thin orchestrator module that owns each and the one-line purpose parsed from the master table in `src/gnn/STEP_INDEX.md`. Read the Step column against the arrows of [@fig:pipeline]: each row's purpose is the transformation that module owns, and the table is regenerated from the index at every build, so it cannot drift from the code it describes. {#tbl:pipeline_steps}

This staged design keeps the architecture modular. The implementation is organized into 45 source packages, one cluster of responsibilities per concern, and is documented across 718 documentation files so that each step's contract, inputs, and outputs are specified independently of the others. New backends or analyses attach to the graph by declaring their dependencies rather than by editing a monolith, and deterministic step ordering makes the processing sequence reproducible. Artifact receipts bind each run to its selected model sources and resolved configuration; numerical replay also depends on the backend, dependency versions, dtype, and random seed, while run identifiers and timestamps may differ. The pipeline is kind-agnostic in its plumbing and kind-aware at its edges: parsing, validation, and export operate on whatever the file declares, while the rendering and execution steps consult the classification of [@sec:model_kinds] to decide which backends a given model can reach and record, explicitly, the ones it cannot.

## The Triple Play links text, graphics and executable programs

The reason for separating a single written language from a multi-stage pipeline is the design goal GNN calls the Triple Play: one model specification, three coordinated modes of existence. The same GNN text supplies a human-readable model description, the declared state-space and factor structure for graphical visualization, and input to supported executable renderers. Source identity and validation receipts connect these representations to the authored model; runtime readiness and model-kind admission govern which simulations can execute. @fig:triple_play depicts these three faces and the shared specification at their center.

![The Triple Play: one GNN text specification (left) and its three coordinated projections (right) — the human-readable text form, graphical model visualizations, and executable simulation code. All three arrows originate at the same source box to show their shared parsed input. Source binding, parameter validation, and semantic-fidelity checks provide evidence of agreement among the projections. The executable node summarizes 12 of 12 registered render targets with implemented Step 12 execution adapters and previews three by name; execution depends on runtime readiness, admitted model kind, and a successful source-bound run receipt. Counts are producer tokens at commit `c6d4efb5a`, and the panel is generated by `scripts/manuscript_fig_triple_play.py`. Take-away: a model is authored once and then read, seen, and run from that single source.](../../output/figures/gnn_triple_play.png){#fig:triple_play width=70%}

Each face derives from a shared authored source. The text is the contract a researcher reads and reviews; the visualizations expose the declared factor-graph structure for inspection and communication; and the executable rendering targets inference frameworks, connecting the written specification to the discrete message-passing libraries for categorical Active Inference [@heins2022], to the reactive message-passing and probabilistic-programming engines that carry the linear-Gaussian kind, and to the broader tooling ecosystem for compositional model representation [@defelice2021]. Common source identity makes the projections traceable, while parameter values, tensor orientation, model-kind semantics, and source-bound numerical results still require validation to establish agreement. A supported model can therefore be read, seen, and run without authoring a separate specification for each purpose [@smith2022]. The Triple Play is governed per kind: renderers and executors apply the computed classification and their declared capability boundaries, and receipts distinguish successful, unsupported, skipped, partial, and failed outcomes for the selected model.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-2-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-3-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# From written assumptions to executable models {#sec:methods}

The GeneralizedNotationNotation (GNN) method carries a plain-text model specification through source-processing transformations, bounded execution, and reporting. Parsing and code generation can be deterministic for fixed inputs and configuration; inference may involve stochastic sampling and depends on the runtime, dtype, and seed. The processing pipeline is organized into 25 numbered steps (steps 0–24), each implemented as a standalone module with a single responsibility. The methods below describe the path that a model travels from notation to executable cognitive model and back to analyzed results, and they state that path per model kind wherever the kinds part ways: the pipeline's plumbing is kind-agnostic, but rendering and execution are kind-aware by design. Every quantity reported in this section is produced from the live repository rather than asserted by hand; the closing subsection makes that contract explicit.

## Parsing declarations and checking exported representations

The pipeline begins by ingesting GNN model files written in the plain-text notation. Parsing (step 3) reads each specification, builds an internal model representation, and re-emits it across a family of structured export formats so that downstream tools, and human readers, can consume the same model through whichever serialization they prefer. The corpus that exercises this stage spans 40 example model files organized into 12 curated corpora, and it spans the model kinds of [@sec:model_kinds]: minimal perception fixtures used to test the parser, discrete categorical agents, continuous linear-Gaussian state-space models, multi-agent swarms, hierarchical two-level compositions, and the scaling-study corpus that grows a single family across state-space sizes. The presence of hierarchical fixtures should be read as a coverage target, not as a claim that every current backend fully executes every hierarchical formulation; scaling hierarchical active inference remains an active research problem in its own right [@rangarajan2026hierarchicalSuccessor]. Treating parsing and export as a single round-trippable stage means a model authored once becomes immediately available as a typed object, a normalized text form, and machine-readable serializations without any manual re-encoding — and because the typed object carries the declared matrix vocabulary verbatim, the kind classification of [@sec:model_kinds] is computed from the parse result rather than re-derived downstream.

### What a round trip can conceal

An exporter can retain a snapshot of the source while printing an incorrect
declaration. Reopening the file then recovers the original model from the
snapshot. A reader inspecting the declaration still sees the wrong type.
We therefore check the visible declaration and the restored object separately.

Consider a likelihood $A$ with observations indexing rows and latent states
indexing columns. An entry $A_{os}$ is the probability of observation $o$
conditional on state $s$. A formal rendering can represent this table as a
function from an observation index to a function from a state index to a
real number. Agda expresses the index domains with finite types. Isabelle
can constrain the domain of a partial map. Maxima records an ordered list
of axis sizes. These encodings make different commitments about types.
None of these declarations alone enforces nonnegativity, unit column sums
or the interpretation of the axes.

The oscillator supplies a complementary test. A transposed rectangular $H$ changes shape and is easy to reject. A transposed square $F$ retains its shape. For a unit displacement in the position coordinate, the predicted change in velocity reads the first column of $F$. The transposed implementation instead uses the first row. A test starting only at the zero state would miss this error in the predicted mean. Coordinate probes expose it before comparing trajectories.

There is a separate ambiguity at input. A row with a singleton first axis
can contain the same ordered numbers as a vector. We resolve that ambiguity
using a compatible numeric declaration. A symbolic extent remains symbolic.
A conflict remains visible to the dimension checker. The visualization
fallback retains the parsed values separately from the flat sample used for
display. This matters for a one-observation likelihood, where dropping the
row axis hides the distinction between a conditional table and a vector of
state weights.

## Validating shapes, axis order and covariance assumptions

A successful parse establishes the model structure. In a run that selects type checking and validation (steps 5 and 6), those stages check whether state spaces, observation modalities, control factors, and their matrices are mutually consistent. The checks catch dimensional mismatches and malformed factor structures at the notation level. Each kind's contract checks the objects its notation declares.

For a discrete categorical specification, validation reads each declared `B` tensor through an orientation diagnostic: the canonical reading is column-stochastic, `B[next_state][previous_state][action]`, matching the pymdp convention [@heins2022] and the transition semantics fixed by [@eq:transition], and the check records every tensor's detected orientation in its receipt. A row-stochastic textbook literal — the transpose of the canonical layout — is flagged with the tensor, state factor, and flipped slice indices named, and the opt-in `--transpose-b` flag maps such literals onto the canonical order at load time instead of failing them, recording the transposition per tensor.

For a continuous linear-Gaussian specification, validation enforces the Gaussian shape contract of [@eq:lgssm_state] and [@eq:lgssm_obs]: `prior_mean` must carry exactly as many entries as the latent state, `Q` and `prior_cov` must be square in the state dimension, and `R` must be square in the observation dimension. A covariance whose shape disagrees with the state or observation declaration is a validation-time diagnostic naming the mismatched matrix and its dimensions, not a broadcast error inside a generated script; and the optional closed-loop declarations are checked as a pair, since a `goal_mean` without a `control_gain` (or the reverse) is an incomplete control structure rather than a passive model.

A shape check alone permits indefinite covariance matrices. For the opening example we separately check symmetry and strict positive definiteness. This is a convenient sufficient condition for the plotted calculation. A deterministic coordinate can legitimately have zero variance in another model. Such a case needs a declared support and a solver that admits singular covariances.

Select the type-checking and validation stages explicitly to obtain their receipts. A render-only selection resolves the parsing dependency and applies the selected backend's own model admission checks during rendering. Execution and analysis retain their own validation and source-bound receipts.

## How renderers translate a model into backend code

The rendering stage turns an admitted specification into backend-specific code or descriptions for 12 registered targets — PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, cpomdp, THRML, ngc-learn. Each backend has a registry key and its own mapping from GNN declarations to that framework's representation of models and inference. The full mapping from registry key to backend is given below.

| Registry key | Backend | Executes |
|---|---|---|
| `pymdp` | PyMDP | yes |
| `rxinfer` | RxInfer.jl | yes |
| `activeinference_jl` | ActiveInference.jl | yes |
| `jax` | JAX | yes |
| `discopy` | DisCoPy | yes |
| `pytorch` | PyTorch | yes |
| `numpyro` | NumPyro | yes |
| `stan` | Stan | yes |
| `bnlearn` | bnlearn | yes |
| `cpomdp` | cpomdp | yes |
| `thrml` | THRML | yes |
| `ngclearn` | ngc-learn | yes |
: Render targets declared in `src/gnn/render/framework_registry.py`, one row per registry key in registry order. The *Executes* column is the registry's own `supports_execution` flag: 12 of 12 backends have a Step-12 executor, and a `render-only` entry would mean generated code with no Step-12 executor. Read this table against [@tbl:model_families], which shows which families actually target each backend. {#tbl:backend_registry}

Because rendering is kind-aware, the registry is best read as a capability matrix rather than a flat list: which backends can render a discrete categorical model, which can render a continuous linear-Gaussian model, and which have execution adapters at Step 12. That per-framework, per-kind view is auto-injected below.

| Framework | Discrete render | Continuous render | Executor status |
|---|---|---|---|
| PyMDP | yes | unsupported | executor |
| RxInfer.jl | yes | yes | executor |
| ActiveInference.jl | yes | unsupported | executor |
| JAX | yes | yes | executor |
| DisCoPy | yes | unsupported | executor |
| PyTorch | yes | yes | executor |
| NumPyro | yes | yes | executor |
| Stan | yes | yes | executor |
| bnlearn | yes | unsupported | executor |
| cpomdp | no | yes | executor |
| THRML | yes | unsupported | executor |
| ngc-learn | no | yes | executor |
: Model kinds each render framework supports, read entirely from the flags in `src/gnn/render/framework_registry.py` — the same source as [@tbl:backend_registry]. A continuous cell of `unsupported` is the renderer's own status for continuous-state models; continuous-only targets do not render categorical models. An executor entry declares dispatch support, not acceptance of every model or inference mode; a render-only entry has no Step-12 executor. Read with [@tbl:model_kinds], which groups the same flags by model kind. {#tbl:framework_capability}

The registry surface of these backends — registry key, display name, implementation language, and which of them the cross-framework gate compares — is summarized in @fig:backend_matrix; the family-by-backend coverage itself is shown in @fig:family_matrix.

![A row records a backend's language, implementation directory and role in reference comparisons. Shaded rows distinguish profiled targets for continuous from declared targets outside that comparison (Stan, ngc-learn).](../../output/figures/gnn_backend_capability_matrix.png){#fig:backend_matrix width=85%}

### Matching a declared composition to a renderer

**Discrete categorical models** use the categorical-capable renderers, subject to each renderer's dimension, parameter, and composition checks. The continuous-only cpomdp and ngc-learn targets report these models as `unsupported`. Experimental THRML must be selected explicitly: it implements fixed-action categorical posterior sampling, with bounded independent or validated joint compositions, and does not optimize policies or expected free energy. Registry membership therefore does not imply categorical support for every target or every categorical composition; the profiled cross-framework reference in [@sec:artifacts_evidence] is a separate, selected comparison.

**Continuous linear-Gaussian models** take the native paths built for them. The RxInfer.jl renderer carries dedicated continuous strategies that emit reactive message-passing code over the Gaussian state-space model; the JAX, PyTorch, and NumPyro renderers generate standalone scripts that filter the belief state numerically — and, when the closed-loop declarations of [@eq:closed_loop] are present, steer it toward the preferred state — with the JAX lane enabling 64-bit precision for the covariance arithmetic; and the Stan renderer emits the model as a probabilistic program. The categorical-only backends — pymdp, ActiveInference.jl, DisCoPy, and bnlearn — do not fabricate a translation: each reports the continuous model as `unsupported`, with a recorded reason, and the status is counted under unsupported framework renderings rather than as a failure — never rendered, never executed, and excluded from the success denominator so the run's rate measures the backends that could actually attempt the model. DisCoPy's boundary is representative: its translator draws categorical POMDP string diagrams and has no linear-Gaussian diagram semantics, so a continuous model is reported unsupported rather than drawn as a discrete stand-in.

**Composed kinds** require admission of the whole declared composition. Supported categorical multi-agent paths map per-agent declarations to their target structures. Native JAX and RxInfer.jl have separate paths for declared independent Gaussian agents and for `gnn_joint_gaussian_filter_v1`. The joint path uses fixed observations and controls and returns the full filtering posterior covariance, including cross-agent blocks. Other continuous-agent compositions are reported `unsupported`. Generic hierarchical paths without a semantic execution contract may compose per-level matrices into a joint POMDP or use the RxInfer.jl two-level strategies. The maintained `block_reset_v1` and `timed_soft_controller_v1` fixtures route to structure-preserving JAX execution and are explicitly unsupported elsewhere. Parameter-learning paths use strategies for the declared Dirichlet matrix. Each path retains its backend-specific capability boundaries.

**Structural wrappers** have no renderable form at all: they declare boundary structure only, with neither a categorical nor a continuous parameterization, so every framework reports them `unsupported` upstream with the structural-spec reason rather than silently rendering them as a discrete stand-in that would fail on missing matrices. The status is the design working, not a defect: a wrapper is an interface statement, and the pipeline's response is to say so in every receipt rather than to guess a model body the author never declared.

By generating code rather than asking authors to port models by hand, the method keeps a single source of truth in the notation while still reaching the discrete message-passing libraries [@heins2022], reactive message-passing lineage [@bagaev2021reactiveMessagePassing], and categorical, diagrammatic frameworks [@defelice2021] that different research communities have built. The underlying mathematics that compatible backends share — inference over the generative model the notation declares, whether that is categorical free-energy minimization [@dacosta2020; @smith2022] or Gaussian filtering and control — is the common substrate the renderer attempts to preserve; where a backend cannot express a kind faithfully, GNN records that boundary as an explicit unsupported status rather than treating all registered backends as equivalent.

### When a recorded choice is evidence

An action and an observed response can have equally many values. Interchanging them then preserves the tensor shape while changing the distribution. The optional `TimedCategorical` profile identifies each axis by variable, role, time offset and size. The renderer checks the declared edges and domains, then forms a joint state $s_t=(x_t,y_t)$ for the example in `tests/render/fixtures/timed/choice-3.md`. Its transition uses the applied control $u_t$ for $x_{t+1}$ and the recorded outcome $r_t$ for $y_{t+1}$. Its emission for a recorded pair is $Q(q_t\mid s_t) A(r_t\mid s_t,q_t)$. The axis order of $A$ places the observed choice between the latent factors.

Consider a forecast with state weights $w_s$ after advancing the last filtered state under a candidate control and the last recorded feedback. Setting the choice to $q$ gives the outcome distribution $\sum_s w_s A(r\mid s,q)$. Observing that choice replaces each weight by $w_s Q(q\mid s)/\sum_j w_j Q(q\mid j)$ when the denominator is positive. This distinction can change the decision that maximizes expected utility. The score measures one step of expected utility and has no epistemic term.

For fixed traces, the generated RxInfer.jl program smooths the joint categorical chain and repeats inference on prefixes to recover filtering distributions. A separate forward and backward calculation checks the native likelihoods and marginals. The program stops on numerical disagreement. The replay in `tests/render/test_timed_rxinfer.py` also compares predictions with independent finite sums. Joint enumeration limits this method to small models.

## Which models can a runtime execute?

### What a runtime receipt can establish

Generated backend code is not left as a static artifact. The execution stage (step 12) runs the rendered models, driving the inference and behavior that the notation describes and producing concrete traces, beliefs, and outputs. The 12 render targets — PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, cpomdp, THRML, ngc-learn — have implemented execution adapters at this step. This is a registry claim, not evidence that every adapter has run in a given environment. Model-kind admission, validated parameters, package and toolchain readiness, supported Python, and remaining budgets determine whether an execution can proceed; the current-run receipt records its actual outcome.

**Discrete executors** run the categorical models end to end, and they guard their own runtime assumptions: the generated pymdp scripts, for example, sanity-check the installed library for the current Agent interface at startup and exit fast with a clear message when an unsupported wheel is present, so a stale environment produces a legible diagnostic instead of a mysterious failure deep in a simulation loop.

**Continuous executors** run the generated standalone scripts over the Gaussian state-space model — filtering to a posterior, and with the closed-loop declarations in place, closing the control loop on beliefs — so a continuous model produces traces on the same terms as a discrete one, on the backends that carry the kind.

**Generator-backed and render-adjacent lanes** extend execution beyond the registry's render paths. The bnlearn lane is generator-backed: it renders a runnable Python program from the same parsed model the other lanes consume, and it skips with a recorded status when the `bnlearn` package is absent, so a lean checkout degrades explicitly rather than failing. A separate execute-side bridge verifies rendered Lean documents against the fep_lean bridge contract, which is how the notation reaches a proof assistant without a render-registry entry. Skipped, degraded, and unsupported lanes are recorded as explicit statuses in the cross-framework comparison rather than silently omitted.

For a successfully executed, source-bound model, this closes the loop from text to numerical traces. Claims about its behavior require the actual result, inference mode, environment, and validation receipts; a generated script or implemented adapter alone does not establish that behavior.

### Comparing a filter with a trajectory sampler

The continuous script generator contains both an online Kalman step and a NumPyro model that conditions on a sequence. A Monte Carlo estimate of an early state using the full sequence targets a smoothing marginal. A forward filter at the same index targets a different law. To design a fair comparison, truncate both inputs at the index of interest, fix the controls and initial law, and compare the final marginal. A second test can compare the entire sequence with a backward smoother [@rauch1965; @sarkka2023]. For posterior draws, include effective sample sizes and Monte Carlo error. A deterministic floating-point tolerance alone cannot judge that comparison.

### Changing the observation schedule without changing the process {#sec:irregular_sampling}

A position sensor can fall silent while the object continues to move. We need to specify what happens between readings before we can ask how an estimate changes with the sampling schedule. Consider a passive linear process $dx=Mx\,dt+L\,dB$, where $B$ is standard Brownian motion and $W=LL^\top$. For a gap $h$, integrating the dynamics gives the transition matrix and process covariance [@vanloan1978; @sarkkasolin2019]

$$
F_h=\exp(Mh),\qquad Q_h=\int_0^h \exp(Ms) W \exp(M^\top s)\,ds .
$$ {#eq:diffusion}

The upper blocks of the matrix exponential of $h\left(\begin{smallmatrix}M&W\\0&-M^\top\end{smallmatrix}\right)$ are $F_h$ and a matrix $U_h$ satisfying $Q_h=U_hF_h^\top$. For long gaps a stable physical process may still have a rapidly growing inverse flow in the lower block. The analysis routine evaluates the exponential on a shorter interval, then repeatedly doubles the transition. Independent increments imply the more general composition law

$$
F_{a+b}=F_bF_a,\qquad Q_{a+b}=F_b Q_a F_b^\top+Q_b .
$$ {#eq:diffusion_composition}

The first noise increment evolves during the second interval. Adding the two covariances directly discards this effect. The routine takes $M$ and $W$ as explicit inputs. The Euler step of the earlier oscillator example remains a discrete model with its own declared covariance.

For measurements at increasing times, we apply [@eq:filter] with the sampled transition for each gap. A fixed observation mask selects rows of the observation matrix and the corresponding principal submatrix of the sensor covariance. With no reading, the prediction becomes the filtered distribution. A backward pass then conditions earlier states on the subsequent data [@rauch1965]. This analysis assumes that the schedule itself carries no information about the state. A detector that stops reporting when a signal crosses a threshold would require a different likelihood.

### What a silent detector reveals about a continuous state {#sec:threshold_detector}

Suppose a measurement was scheduled. A working detector sends an alarm exactly when $V=X+\epsilon>T$. The forecast $X\sim\mathcal{N}(m,s^2)$ and the measurement noise $\epsilon\sim\mathcal{N}(0,r^2)$ are independent, with $s,r>0$. The channel fails independently with probability $p$. We observe only whether an alarm arrived. Write $\Phi$ and $\phi$ for the standard normal distribution function and density. The probability of silence at a given state and its marginal probability are

$$
\begin{aligned}
P(\text{silence}\mid X=x)&=p+(1-p)\Phi((T-x)/r),\\
Z=P(\text{silence})&=p+(1-p)\Phi(a),\quad
a=(T-m)/L,\quad L=\sqrt{s^2+r^2}.
\end{aligned}
$$ {#eq:silence}

The probability that the channel worked given silence is $w=(1-p)\Phi(a)/Z$. In this component the analogue value lies below the threshold. To recover state moments, regress $X$ on $V$ with slope $s^2/L^2$. The residual is independent of $V$. Truncation shifts the conditional mean of $V$ by $-L\lambda$ and multiplies its variance by $1-\lambda(\lambda+a)$, where $\lambda=\phi(a)/\Phi(a)$ [@tallis1961]. Channel failure leaves the forecast intact. Mixing the two components gives

$$
\begin{aligned}
\delta &=-s^2\lambda/L, \qquad
v_-=s^2-(s^4/L^2)\lambda(\lambda+a),\\
\mathbb{E}[X\mid\text{silence}]&=m+w\delta,\\
\operatorname{Var}(X\mid\text{silence})&=wv_-+(1-w)s^2+w(1-w)\delta^2 .
\end{aligned}
$$ {#eq:silence_moments}

The final term captures uncertainty about which component produced the silence. An alarm resolves that uncertainty. Conditional on delivery, reflecting both state and threshold reduces the upper event to the lower truncation above. For rare events, the implementation computes the tail ratio and its derivative by a continued fraction [@lee1992], avoiding cancellation in the variance.

The resulting density is generally non-Gaussian. A later Gaussian update using these moments would introduce an approximation. The reporting rule matters here. Carefully chosen stochastic triggers can instead preserve Gaussian filtering distributions [@han2015].

## Forecasting a continuous signal through a switching link {#sec:clocked_detector}

A signal can evolve while its instrument is unavailable. Choose two record times $t_0<t_1$ and a forecast time $t_2>t_1$. Let $X$ be a stationary, unit-variance Ornstein--Uhlenbeck process with positive decay rate $\lambda$ [@sarkkasolin2019]. Over a gap $h$ the conditional mean is $e^{-\lambda h}X_t$ and the conditional variance is $1-e^{-2\lambda h}$. Independently, a stationary binary link $U$ copies its current state with probability $e^{-\kappa h}$ and otherwise redraws with availability $a$. Both processes advance across idle slots.

An alarm requires a positive signal and a working link. Silence in this binary protocol includes an undiagnosed outage. A diagnostic identifying an outage gives different evidence. A poll omitted by design and a record erased independently each contribute unit likelihood conditional on the schedule and mask. These assumptions would fail if a controller suppressed records in response to their values.

Write $S_i=\operatorname{sign}(X_{t_i})$ and $c_{i,j}=2\arcsin(e^{-\lambda|t_i-t_j|})/\pi$ for the sign correlation [@goemans1995]. Expand the product of indicators $(1+s_i S_i)/2$ for $s_i\in\{-1,1\}$. Reflection symmetry cancels odd moments and leaves

$$
P(S=s)=\frac{1+c_{0,1}s_0s_1+c_{1,2}s_1s_2+c_{0,2}s_0s_2}{8}.
$$ {#eq:clocked_signs}

Multiplying this expression by the link path probabilities and summing compatible paths gives the posterior of $(S_2,U_2)$. Its positive, online cell gives the probability of another alarm. After silence, the signal and link can be dependent under the posterior even though their priors were independent.

## Recording long runs, checkpoints and recovery

GNN 3.0.0 extended the pipeline with three safe-by-design orchestration contracts that let an extended run be observed, paused, resumed, and audited without ever mutating live infrastructure. *Durable observation streams* record file- and array-backed stream manifests with content checksums and replayable execution traces, so that a long run can be re-derived deterministically before any live sensor or device-backed stream is introduced. *Resumable run sessions* carry run-session manifests with atomic checkpoint and resume, status inspection, and cancellation-safe cleanup, so that an extended model-family acceptance run can be interrupted and resumed without corrupting partial state. *Auditable container plans* generate hardened container plans together with an explicit static security review and a rollback descriptor, deliberately stopping short of touching any real cluster. Each contract only generates and validates data; none performs live mutation, and each is governed by a strict acceptance gate and exercised through dedicated Model Context Protocol tools. @fig:orchestration shows how the three contracts compose into one inspectable orchestration surface.

![The three safe-by-design orchestration contracts introduced in GNN 3.0.0, side by side inside the dashed boundary that states their shared invariant: generate and validate data only, never mutate live infrastructure. Each column names the contract's source module under `src/gnn/pipeline/` and chains its stages top to bottom — StreamManifest, ExecutionTrace, and replay for durable observation streams; checkpoint, resume, status, and safe cleanup for resumable run sessions; generate, static security review, and rollback for container plans. Arrows give the order the stages run in, and nothing exits the boundary. The panel is a fixed-layout drawing of the three contracts; the acceptance gates and the Model Context Protocol tools that exercise them are described in the text above. Take-away: long-running orchestration gains capability only as fast as it becomes inspectable.](../../output/figures/gnn_orchestration.png){#fig:orchestration width=85%}

## Tracing results from execution to report

The final group of stages turns execution results into interpretable evidence. Analysis (step 16) processes the outputs of execution into structured findings; visualization (step 8) and the rendering of figures (step 9) translate model structure and results into graphical form, supporting the graphical leg of the Triple Play; and the reporting stage (step 23) assembles these artifacts into a coherent summary of what the model is and how it behaved. Known output locations and current-run identity indexes connect a notation file to its report artifacts. Tracing a figure or number requires its selected model identity and source, script, result, and artifact receipts; an output path alone is insufficient evidence of a current run. Analysis reads the per-kind rendering and execution receipts as well: a continuous model whose categorical-only lanes report `unsupported` yields a different evidence profile than one whose continuous-capable lanes failed, and the reports keep those situations apart.

## Binding manuscript claims to source revisions

The repository counts in this manuscript come from `scripts/z_generate_manuscript_variables.py` using the repository state at commit `c6d4efb5a`. The producer reads that commit's source surfaces directly — the step modules, the source tree, the model-family manifest, and the framework registry — together with the project's maintained ledgers, notably the Model Context Protocol tool audit (`src/gnn/mcp/audit_report.json`, itself regenerated by the test suite). From these it emits a manifest of named tokens — counts of pipeline steps and their modules, source packages and files, model families, backends, example files partitioned by model kind, tests, and tools — plus the two capability tables this manuscript injects: the model-kind table ([@tbl:model_kinds]) and the framework capability matrix ([@tbl:framework_capability]). The renderer substitutes the tokens into the prose at build time. Filesystem-derived counts are recomputed on every run; ledger-derived counts (such as the backend registry) are re-read from a fixed repository state, so a fixed repository state yields the same values, and authors are prohibited from hard-coding any number that has a corresponding token. This makes the manuscript a faithful, regenerable description of the system it documents: when the 25-step pipeline, the 12 rendering backends, or the 40-file example corpus change — or when the discrete-to-continuous exemplar balance shifts — the reported numbers change with them on the next build, and `scripts/check_manuscript_tokens.py` fails the build if a section reintroduces a literal that a token already owns.

### Processing large collections in bounded batches

Parsing/serialization and type checking accept an explicit per-step file-worker limit. Spawned processes compute file outcomes while the parent owns publication in the frozen model-selection order. Admission retains source identities and rejects noninteger or out-of-range limits before output setup. Scheduling and publication check cancellation and the run deadline, and abnormal process completion triggers cleanup of the owned children. Independent pipeline-step concurrency has a separate limit, so concurrently running steps may each create a file pool; neither setting specifies CPU affinity or a global operating-system quota. The default remains serial because worker startup and serialization can exceed the cost of processing small files. Profiling records unprofiled wall times, separate parent and terminated-child CPU times, runtime/source/input identities and the PIDs that actually return results; deterministic traces describe their calling thread rather than unobserved worker internals.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-3-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-4-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# What the implementation evidence establishes {#sec:artifacts_evidence}

The sensor experiments below use stated model parameters. We give their derivations and test the numerical results independently. The implementation survey uses a different source of evidence. Its counts and figures come from repository artifacts at commit `c6d4efb5a`.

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

![Model-family coverage across the registered rendering backends: one row per family from `input/model_family_manifest.json`, one column per backend from `src/gnn/render/framework_registry.py`, and a red cell wherever the family declares that backend in its `frameworks` field. The right-hand count states how many backends each family declares; the grid is deliberately sparse — most families declare a single backend, and only continuous, discrete, and gridworld declare several. Read it as declared intent, not as profiled outcomes: the gates described below supply the outcomes. The matrix is generated from the two registries at commit `c6d4efb5a`.](../../output/figures/gnn_family_framework_matrix.png){#fig:family_matrix width=85%}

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

The repository's scale is itself evidence of the surface that the gates and pipeline cover, and it is reported in @fig:repo_metrics directly from the tracked files at commit `c6d4efb5a`.

![Repository-scale counts on a logarithmic axis: pipeline steps, model families, registered backends, render-target execution adapters, Model Context Protocol tools, source packages, test files, example models, and documentation files. Every bar is annotated with its exact value, and every value is a producer token read from `output/data/manuscript_variables.json` at commit `c6d4efb5a` — the same token map that substitutes the prose counts. The figure-freshness suite binds the committed image digest and its recorded producer inputs and counts; semantic content and visual correctness require their own review. The two backend bars are deliberately distinct: *registered backends* (12) counts render targets, *render-target adapters* (12) counts the render-target subset with implemented Step 12 execution adapters. It excludes the separate execution-only Lean bridge and is not a count of observed native runs. Read the chart as the scale of the surface the pipeline maintains, not as a quality measure.](../../output/figures/gnn_repo_metrics.png){#fig:repo_metrics width=80%}

The test suite comprises 802 test files containing 8185 test functions, exercising a source base of 836 Python files across 45 packages (250113 lines of source). The pipeline's step modules — the thin orchestrators named in [@tbl:pipeline_steps] — number 25, one per numbered step. The Model Context Protocol surface — which exposes GNN's capabilities to external agents and tools — provides 165 tools across 36 modules. The pipeline itself runs as 25 steps (0–24), and 13 figure artifacts from the rendering of figures, models, and reports are committed under `output/`, of which 13 are the manuscript's own.

## How to qualify a scientific claim

A claim is manuscript-ready only when it is bound to a verifiable artifact. Concretely, every claim in this manuscript must rest on one of four support types:

- A retained passing test or validator command receipt, bound to the source revision, selected inputs, environment, and artifacts — for example a scoped execution of the semantic-fidelity or cross-framework gates above.
- A generated output produced by a deterministic producer, such as the figures rendered from the family and repository scans, or the token values emitted by the manuscript-variable producer that backs every number on this page.
- A source ledger, manifest, or configuration file that fixes a declared value or capability; actual execution still requires its own result receipt.
- A resolved entry in `references.bib` for any external-literature claim [@friston2010; @parr2022].

The pipeline records its own evidence trail under `output/`. The run-level summary is written to `output/PIPELINE_REPORT.md`, and the per-step execution record — including which steps ran, their status, and their artifacts — is captured in `output/00_pipeline_summary`. Readers should use those current-run records and their identity bindings to assess actual pipeline outcomes. Repository counts and declared capability tokens describe the source surface and do not by themselves establish native execution or scientific correctness. When a value would otherwise need a literal number with no producer behind it, the discipline is to omit the number rather than to hard-code it.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-4-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-5-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# Reproducing a model and its published results {#sec:reproducibility}

Reproducibility in GNN is a source- and run-binding contract across the 0–24 processing steps. Fixed-source parsing and token production are distinct from stochastic inference, dependency provisioning, and environment-dependent execution. Reproducing a reported outcome requires the selected inputs, configuration, source revision, dependencies, dtype, seed, and retained command and artifact receipts. The commands below reproduce the pipeline, the validation gates, and the manuscript from clean checkouts of GNN and its render template.

Reproduction starts by deciding what should agree. For the opening pages, preserve the text files, parser revision, chosen reading, numerical precision and figure sources. For an experiment, also preserve the observations, model parameters, random streams and inference settings [@wilson2017]. When comparing versions, run the same fixed fixture first under the recorded dependencies and then under the candidate dependencies. Attribute any difference to the first stage at which a recorded intermediate changes.

## A minimal run from a clean checkout

A bounded smoke run parses and validates the discrete examples. From the GNN checkout, install the locked development environment and select the parsing, type-checking, and validation stages:

```bash
uv sync --frozen --extra dev
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/discrete \
  --output-dir "$(mktemp -d)" --only-steps 3,5,6 --skip-llm
```

For pipeline-wide coverage, omit the step selection. The broader command includes setup, tests, and any admitted rendering and execution:

```bash
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/discrete \
  --output-dir /tmp/gnn-smoke \
  --skip-llm
```

The pipeline writes artifacts under the chosen output directory. The `--skip-llm` flag skips LLM processing and selects rule-based intelligent analysis. Setup and optional backend tools can still use the network. Default framework selection excludes experimental targets. Dependency readiness, model-kind admission, configured stages, and budgets determine the work performed. Inspect the current-run statuses and terminal exit code (0 success, 1 error, 2 warning). To exercise the registered families, use the manifest-driven acceptance gate below. Pointing `--target-dir` at `input/gnn_files` selects that tree's 12 corpus directories. All 9 registered family target directories lie inside that tree, so a single invocation reaches every registered family.

The discrete family exercises the categorical kind end to end. The continuous linear-Gaussian kind smoke-runs the same way, and the contrast between the two runs is itself a check of the per-kind contract:

```bash
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/continuous \
  --output-dir /tmp/gnn-smoke-continuous \
  --skip-llm
```

This selects the continuous specifications for the same pipeline. Admitted, ready continuous-capable lanes can render and execute filtering (and, for the closed-loop exemplar, belief-steering) programs; categorical-only targets record `unsupported`, while readiness and budget failures retain their own outcomes. A reader comparing the two receipts sees the kind taxonomy behaving as described in [@sec:system_context]: same pipeline, same steps, per-kind rendering and execution reach.

**Replaying the irregular observation example**

The calculation in [@sec:missing_reading] uses the analysis module `src/gnn/analysis/linear_diffusion.py`. With SciPy installed in the development environment, run

```bash
uv run --frozen --no-sync python -m pytest tests/analysis/test_linear_diffusion.py -q
```

The accompanying guide `docs/gnn/advanced/irregular_sampling.md` gives the inputs and the expected scalar update. The interactive example in the same directory evaluates the closed form. Vary the sign of the final reading and check that the smoothed mean changes sign while its variance stays fixed.

**Checking the forecast as well as the observations**

For [@sec:clocked_forecast], run

```bash
uv run --frozen --no-sync python -m pytest tests/analysis/test_clocked_detector.py -q
```

The test integrates over the middle Gaussian value and compares the resulting joint law with [@eq:clocked_signs]. It parses the finite model in `docs/gnn/advanced/clocked_projection.md` and checks every conditional forecast. A separate comparison verifies [@eq:clocked_tv]. The private clock section carries the schedule as data for this example. The format checks compare selected mathematical fields and extension text. They leave raw formatting and full document identity outside the claim.

**Reproducing the threshold and sensor-choice experiments**

The calculations in [@sec:threshold_detector] and [@sec:sign_plans] use explicit inputs to the analysis module `threshold_sensor.py`. Run the following from the repository root.

```bash
uv run --frozen --no-sync python -m pytest \
    tests/analysis/test_threshold_sensor.py \
    tests/analysis/test_sign_projection.py -q
```

The tests integrate the continuous likelihood against the forecast and independently integrate the conditional report probabilities for correlated sensors. They check the crossing by bracketing it, test perfectly shared errors and compare the modal sequence to the first-action probabilities. The guide `docs/gnn/advanced/threshold_observations.md` includes a Python replay. Open the adjacent HTML file offline to vary delivery loss, correlation and precision. The continuous experiments use explicit parameters outside the parser. The finite models in the same directory pass through the strict GNN extractor. The projection test resolves each variable’s ontology identifier, checks the source of every matrix and evaluates [@eq:sign_risk]. This test covers extraction and the mathematical calculation. Execution by generated programs requires separate evidence.

## Checking declarations, translations and execution

GNN provides strict gates with distinct verification scopes. The model-family acceptance gate runs the selected manifest families and evaluates their declared acceptance profiles; its receipt must record actual execution, unsupported and skipped work, and failures:

```bash
uv run python scripts/run_model_family_acceptance.py \
  --manifest input/model_family_manifest.json \
  --output-dir output/model_family_acceptance --strict
```

The following checks isolate representation errors before running an
inference backend.

```bash
uv run python -m pytest -q tests/parsers/test_formal_serializer_shapes.py \
  tests/gnn/test_matrix_literal.py tests/parsers/test_markdown_section_headings.py
```

The first suite inspects declarations, recovers the model and checks
format detection without a filename extension. The matrix suite compares
numeric arrays across readers using the same example files. Its small
fixtures supply independent expected arrays so that agreement on an
incorrect shape can also fail. The heading tests separate quoted examples
in annotations from model sections. Native execution of an exported
program requires its own toolchain and evidence.

The semantic-fidelity gate verifies that a parse → serialize → parse round trip preserves variables, edges, dimensions, parameter shapes and values, parameter metadata, equations, time semantics, and ontology mappings across the 9 model families; the cross-framework gate profiles the 7 maintained backends (PyMDP, RxInfer.jl, JAX, NumPyro, PyTorch, ActiveInference.jl, DisCoPy) — refusing any framework outside that set — and records explicit compatible and unsupported statuses rather than silently degrading. Both write their ledgers to an output directory of your choosing:

```bash
uv run python scripts/run_semantic_fidelity_gate.py \
  --manifest input/model_family_manifest.json \
  --output-dir output/semantic_fidelity --strict
uv run python scripts/run_cross_framework_reliability.py \
  --manifest input/model_family_manifest.json \
  --output-dir output/cross_framework --strict
```

Under `--strict`, required mismatches make these gates exit non-zero, so these commands double as assertions in an automated reproduction run. Code-quality reproducibility is enforced separately through the developer command reference: `just lint` runs the Ruff linter over `src` and `scripts`, and the broader `just quality` recipe chains formatting, terminology, documentation, type, and security checks for a full pre-commit gate.

## Rebuilding the manuscript from a recorded revision

The producer derives repository counts and capability claims from tracked files at the current commit. It writes the token map and table claim ledger under `output/data/`. The template invokes that producer and hydrates the manuscript into `output/manuscript/`. From the GNN checkout, check the existing publication custody before rebuilding and regenerate the figures:

```bash
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
uv run --frozen --no-sync python -m scripts.manuscript_build_figures
```

Use the template revision declared in `docs/releases/receipts/manuscript_render_manifest.json` to reproduce the publication. From a separate checkout of the template containing this repository as a real directory at `projects/active/GeneralizedNotationNotation`, export the measured template revision and build epoch and render the PDF, HTML, and slide decks:

```bash
export GNN_TEMPLATE_REVISION="$(git rev-parse HEAD)"
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
uv sync --frozen
uv run --frozen --no-sync python scripts/pipeline/stage_03_render.py \
  --project GeneralizedNotationNotation
```

From the GNN checkout, prepare the rendered evidence by removing personal path prefixes:

```bash
uv run --frozen --no-sync python scripts/z_record_manuscript_render_manifest.py --prepare
```

From the same template root, validate the publication and write the Stage 04 reports:

```bash
uv run --frozen --no-sync python scripts/pipeline/stage_04_validate.py \
  --project GeneralizedNotationNotation
```

The validation stage checks the rendered outputs and their evidence, including the generated tables and their claims. From the GNN checkout, compare the fresh evidence with the existing custody manifest:

```bash
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py
```

For an intentional source or template update, run the rendering and validation commands and explicitly record the renewed custody manifest from the project checkout:

```bash
uv run --frozen --no-sync python scripts/z_record_manuscript_render_manifest.py
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
```

Commit the manifest with the new publication and Stage 04 evidence. The scheduled custody check leaves the baseline manifest intact.

The render needs a LaTeX installation providing the packages listed in `docs/manuscript/preamble.md` plus `seqsplit`; the template guards `seqsplit` with `\IfFileExists`, so a missing copy degrades rather than failing the build.

Because the variables file is regenerated before rendering, the counts in the rendered PDF track the repository state at the commit recorded in `output/data/manuscript_variables.json` (`c6d4efb5a`): a code change that alters, for example, the test inventory (802 test files, 8185 test functions) propagates into the prose on the next regeneration without any manual editing.

## What to preserve with a reported result

- Do not cite results that cannot be regenerated or directly traced to a command in this repository.
- Keep generated outputs under `output/` and maintained manuscript source under `docs/manuscript/`. Regenerate owned build artifacts when their inputs change, and preserve the raw command receipts and numerical results needed to substantiate historical runs.
- Express generated repository counts in the prose as a double-brace `{{...}}` token substituted by `scripts/z_generate_manuscript_variables.py`, never as a hard-coded number.
- Keep private data, credentials, and unpublished sensitive details out of the manuscript and out of version control.
- Record the exact verification commands — the smoke run, the acceptance and fidelity gates, and `just lint` — before marking this manuscript publication-ready.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-5-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-6-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# Limits of the implementation and research directions {#sec:limitations_next_steps}

## Where comparisons remain incomplete

GNN 2026.12.12 is a working system with deliberately scoped boundaries, and it is worth stating those boundaries plainly rather than implying broader completeness than the artifacts support. The reliability gates that underpin our confidence in the system — the semantic-fidelity ledger and the cross-framework reliability ledger — are reproducible by command and recorded against the 9 model families, but this manuscript does not assert a particular full-suite pass rate as a headline number. Pass and skip counts shift with the local toolchain, the presence or absence of optional simulation dependencies, and whether the optional Ollama integration paths are exercised, so we retain the reproducing command together with its source, environment, selected-input, and artifact bindings, leaving run-specific tallies in the ledgers and execution traces. A fresh run supplies new evidence for its own environment; it does not replace a preserved historical receipt.

A second limitation lives at the boundary between the model families and the rendering backends. GNN registers 12 simulation backends, but coverage across the family-by-backend matrix is intentionally uneven, and the gaps are recorded as explicit *profiled-unsupported* statuses rather than silently omitted. The cross-framework acceptance check is anchored on the continuous family, where RxInfer.jl, JAX, PyTorch, NumPyro are compared directly; selected continuous and hierarchical lanes carry profiled-unsupported markers at the render and execute steps (Steps 11 and 12) for backends that cannot yet faithfully realize their continuous-state or temporal-depth structure. An unsupported status with a recorded reason is more trustworthy than a forced translation that misrepresents the model. It also reflects the state of the surrounding literature, where expected-free-energy formulations, variational-inference reductions, and hierarchical active-inference methods are still being actively refined rather than collapsed into one settled executable recipe [@champion2024reframingEfe;@nuijten2026typeInference;@rangarajan2026hierarchicalSuccessor]. The practical consequence is that not every model expressible in the GNN syntax can be executed on every registered backend today, and authors should consult the profiled-unsupported ledger that `scripts/run_model_family_acceptance.py` writes — the command is given in [@sec:reproducibility] — before assuming a given family will round-trip through a given framework. The per-kind shape of that matrix matters as much as its gaps: the categorical-only backends report the continuous linear-Gaussian kind `unsupported` by declared capability rather than by accident, structural wrappers have no renderable model body and are reported `unsupported`, and the recursive corpus is reserved for bounded proposal-only `--autonomous` runs and holds no committed models yet — boundaries recorded where the kinds are defined ([@sec:model_kinds]) rather than discovered mid-run.

A third limitation is one of scope rather than capability. The formal account in [@sec:system_context] fixes each kind's parameterization as given — the categorical tensors `A`, `B`, `C`, `D`, and `E` of the discrete kind and the system matrices, Gaussian prior, and optional control declarations of the linear-Gaussian kind — and states only belief-level inference: state and policy inference for the categorical kind ([@eq:vfe], [@eq:efe]) and fixed-parameter filtering and control for the continuous kind. GNN can also express *parameter* learning: a matrix may be declared as a latent variable with a Dirichlet prior, and the repository ships both a corpus model that does so (`input/gnn_files/learning/dirichlet_likelihood_learning.md`, which learns its likelihood matrix `A` from observations by joint variational message passing) and the renderer strategy that emits code for it (`src/gnn/render/rxinfer/_strategies_learning.py`). That corpus directory is registered in no manifest family — the unregistered set is exactly `input/gnn_files/learning`, `input/gnn_files/recursive`, `input/gnn_files/thrml` — so parameter learning is exercised by neither the semantic-fidelity nor the cross-framework ledger and carries no figure or table in this manuscript. We state it here as implemented-but-out-of-scope rather than leave the omission to be inferred from the family tables.

Experimental targets also have explicit admission boundaries. THRML performs fixed-action categorical posterior sampling with bounded independent or validated joint composition; it does not supply Gaussian inference or policy/EFE optimization. cpomdp accepts linear-Gaussian models with resource-admitted finite policy search, and rejects unsupported kinds or over-budget search rather than reducing the request silently. Both require explicit framework selection, so registration does not promote either into the default execution set.

Finally, several capabilities depend on optional dependencies that are not part of the minimal install. The simulation frameworks themselves, the audio sonification path, the LLM-enhanced analysis step, and the interactive visualization step all require extra packages that a lean checkout will not have, and readiness diagnoses distinguish absent packages, toolchains, unsupported Python, failed probes, and timeouts. Their recorded outcomes depend on the step's requirements; missing dependencies or required unfinished work do not establish successful execution. This keeps the core parse-validate-export-visualize spine runnable in constrained environments, but it means a full 0–24 traversal of all 25 steps reflects the optional surface that a particular machine has installed. We consider this an acceptable engineering trade for portability, but it is a limitation a reader should hold in mind when interpreting any single end-to-end run.

## What a new model family must demonstrate

A proposed extension should supply a written law, a minimal file, an independent calculation and a case that should be rejected. Agreeing on the names of new variables is only the first step. The following examples specify research tests. They carry no claim of general runtime support.

### Nonlinear sensors and particle approximations

Consider $y_t=x_t^2+v_t$ with a symmetric state prior and independent Gaussian noise. A large positive reading can favour both signs of the state. A single Gaussian approximation can put its mean near a value that has very little posterior density. For a short scalar problem one can integrate the density on successively finer grids and compare tail probabilities as well as moments. A particle filter adds a proposal distribution, weights and a resampling rule [@gordon1993]. Record those choices and use replicated seeds to estimate the variation in the comparison. This test would distinguish a poor approximation from an incorrectly translated likelihood.

### Switching dynamics and coupled latent processes

In [@sec:clocked_detector] a binary regime controls delivery. The finite likelihood answers one fixed prediction query. Iterating its identity transition would hold the forecast category constant. Extending that construction to longer histories requires a new joint law or an explicit approximation with an error criterion.

A discrete regime can select the matrices of a continuous process [@ghahramani2000]. State whether the incoming or outgoing regime chooses the transition and whether it also switches the observation noise. For a short sequence, enumerate regime paths, run conditional Gaussian filters and sum the path likelihoods with their prior weights. Interchanging the regime timing should change an asymmetric example. A classification that recognises both kinds of variable is insufficient evidence that a renderer preserves this coupling.

### What changes when sampling depends on the state?

The calculation in [@sec:irregular_sampling] covers passive linear diffusions observed according to a fixed schedule. The analysis routine can evaluate an irregular sequence directly. For a regular interval it can supply a parameter mapping to the existing continuous extractor when the sampled covariance is positive definite. An irregular schedule has no equivalent single pair of transition and covariance matrices in general.

The threshold calculation in [@sec:threshold_detector] covers one scheduled attempt. Continuous monitoring raises a different question. An instrument may signal the first time a trajectory crosses a threshold. Even when the state at the end of the interval lies below that threshold, the path may have crossed it earlier. A continuous monitoring model needs a survival probability for the path and a law for missed transmissions. Repeated tests also require propagating the full conditional distribution or measuring the error introduced by an approximation. A fixed mask, a scheduled silent detector and a monitored interval therefore call for distinct observation models.

### Evidence for a shared implementation

A small analytical test can settle a particular identity. Simulation-based calibration asks a wider question. Generate parameters and data under the stated joint law and examine the ranks of the generating parameters among posterior draws, accounting for dependence and ties [@talts2018]. Even successful calibration under a simulated law leaves the model's adequacy for field observations open. Publish the tests, applicable models, failed cases and uncertainty together so a proposed extension can be assessed independently of its implementation.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-6-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-7-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# Source files and independent calculations {#sec:source_surface}

This supplement records the top-level source surfaces a reader or reviewer should inspect before turning any prose in the main manuscript into a verifiable claim. Each surface below is authored material under version control; the generated artifacts it produces are described separately so that the boundary between hand-written source and reproducible output stays explicit.

The `src/` tree is the executable core of GNN. It is organized into 45 Python packages spanning 836 source files and roughly 250113 lines of code. Alongside these packages sit the 25 top-level step modules (0–24) that implement the numbered pipeline as thin orchestrators delegating into the packages, each module owning one stage of the progression from a parsed GNN text model through visualization, type checking, code export, and executable cognitive simulation. A claim about declared pipeline behavior should identify its source implementation; a claim about actual execution additionally requires a source-bound command and result receipt.

The `input/` tree holds the model corpora that exercise the pipeline. Its `gnn_files/` subtree contains 12 corpus directories organized by model family, together totaling 40 example files — 30 discrete-state specifications and 10 continuous linear-Gaussian specifications, the partition the manuscript's model-kind accounting uses ([@sec:model_kinds]). The cold-start index `input/gnn_files/INDEX.md` catalogues every exemplar with its kind and task folder, and the `recursive/` directory is reserved for bounded `--autonomous` proposal-loop runs, holding no committed models. Every model file under `input/` lives in that subtree, so the 40-file count covers the whole tree. A `model_family_manifest.json` enumerates the 9 registered families and their target directories. This manifest is the authoritative registry that downstream steps and the manuscript variable producer read when they report family counts and cross-framework coverage; it should be consulted directly rather than inferred from directory listings.

The `scripts/` tree contains the thin orchestrators that gate and reproduce the project. These include acceptance scripts that evaluate scoped pipeline runs, reliability gates that check selected semantic and coverage contracts, and the manuscript variable producer (`src/gnn/manuscript/variables.py` driven from this layer) that emits the double-brace `{{...}}` token values consumed throughout the manuscript. Treating these scripts as the source of reproduction commands keeps reported numbers bound to what the code actually computes.

The `docs/` tree is the prose and reference surface, comprising 718 files of specification, tutorial, and design documentation for the GNN language and its Active Inference grounding [@gnn2023]. It is the place to verify that a manuscript statement about GNN syntax or semantics matches the documented language rather than a convenient paraphrase.

The `output/` tree collects per-step pipeline artifacts: the data dumps, intermediate representations, validation reports, and the 13 figure artifacts committed under it. Generated build artifacts can be regenerated from bound inputs, while raw receipts and numerical results preserve evidence of particular runs. Reproduction requires their source and environment bindings; the directory location alone does not establish current-run evidence. Notably, `output/data/manuscript_variables.json` is where the manuscript's substituted token values are materialized.

## How packages expose their interfaces

The 45 packages are not free to import one another. `pyproject.toml` declares 12 import-linter contracts, each of which forbids a named set of imports. Most fix a direction of dependency: the shared operations stay below both transports, the pipeline below the report step, the parsers, types and importer reader below the transports and the execution step, and extraction below rendering. `tests/architecture/test_dependency_direction.py` checks the same directions from the syntax tree, counting imports written inside functions and type-checking blocks, and it freezes the set of package pairs that still depend on each other in both directions, so that set can shrink but cannot grow unnoticed. Where an implementation moved to satisfy a contract, the earlier import path re-exports the same objects, and the tests assert that identity. These contracts state which imports are refused. They do not establish that the packages behind them can be installed separately.

A repository that applies GNN records the upstream revision it consumes. The released reader `src/gnn/importers.py` handles supported JSON pin records and validates the member's specifications with the installed parser. Step By Step pins a Git revision in `pyproject.toml` and runs `gnn validate --strict` on its authored models through its locked local gate. `docs/downstream/importers.json` registers 52 importers, of which 44 pin the v6.0.0 release by tag and commit. `scripts/check_importer_registry.py` checks the registry against its prose form and this repository's tags without network access. The `--online` mode compares each public row with the declaration on the member's default branch. Each member's own gate decides whether its specifications parse at the recorded revision.

A downstream application can inspect a model before choosing a renderer.
The model record (`gnn-model-record/v1`) binds the original source bytes to the
parser view, extraction diagnostics, model kinds, section compliance and type
checks. A consumer can validate the record against its packaged JSON Schema
and verify the source digest independently. A readable but incomplete model
retains its diagnostics and digest. A file that cannot be read yields a
separate error response. The examples in `examples/model_records/` exercise
these outcomes. A successful compliance check establishes that the two
language gates passed. Interpreting a transition tensor also requires its
axis provenance, and a numerical claim requires the source-bound comparisons
described in the evidence chapter.

## Which files a reader should edit

`src/`, `scripts/`, `input/`, and `docs/` are authored and reviewed. The `output/` tree holds generated artifacts and retained run evidence. Its `manuscript/` directory contains token-substituted copies of the authored `docs/manuscript/` sections. Regenerate build artifacts when their inputs change and retain the receipts that document historical outcomes. The commands in [@sec:reproducibility] reproduce per-stage artifacts, the token map and hydrated sections, the 13 manuscript figures, and the template's PDF, HTML, slides, and validation reports. `scripts/check_manuscript_tokens.py` checks that derived quantities use tokens. The resulting 97-entry map is committed at `output/data/manuscript_variables.json`. The same gate cross-checks the citation keys in the prose against `docs/manuscript/references.bib`. This manuscript quotes no private or unpublished material.

**Checking the choice between two readouts.** The clocked projection in `docs/gnn/advanced/clocked_projection.md` gives the earlier report likelihoods and a prior on the future sign and link. Multiplying the appropriate row by the prior and normalizing produces the masses for [@eq:readout_odds]. The policy comparison uses a separate pair of future observation laws. The projection's uniform preferences concern only its earlier records.

The calculation in `src/gnn/analysis/clocked_detector.py` evaluates the remaining entropy after silence. The tests in `tests/analysis/test_sign_readout.py` instead form a joint table of signs and reports for each policy, compute mutual information directly, and subtract the prior penalty. The diagram in @fig:readout_choice reads the clock from the parsed GNN source. Holding the forecast time fixed isolates the effect of the model reduction.

## Recomputing the graphical abstracts {#sec:atlas}

The source examples are `input/gnn_files/basics/static_perception.md` and `input/gnn_files/continuous/damped_oscillator_bias.md`. The public parser supplies both parameter sets to `src/gnn/manuscript/atlas.py`. The calculations are deterministic. The observation below is illustrative and carries no claim of experimental measurement.

![A common time graph and two predictive laws at the first measurement.](../../output/figures/gnn_atlas_cover.png){#fig:atlas_cover width=58%}

The bars in [@fig:atlas_cover] are the entries of $AD$. The curve is the first marginal of the Gaussian with mean $Hm$ and covariance $HPH^\top+R$. Its area integrates to one in measurement units. Its height has different units from the bars. The arrows describe the time structure shared by the examples, with the single-reading calculation using just the first slice.

![A conditional distribution beside the oscillator readout.](../../output/figures/gnn_atlas_matrices.png){#fig:atlas_matrices width=66%}

For [@fig:atlas_matrices], multiply each matrix by its last coordinate vector. One result gives a categorical distribution and the other the change in two expected readings per unit of bias. Testing the effect of a named coordinate also diagnoses an ordering error that can leave dimensions unchanged.

![Joint mass and posterior mass for alternative readings.](../../output/figures/gnn_atlas_conditioning.png){#fig:atlas_conditioning width=68%}

Each joint bar in [@fig:atlas_conditioning] is a row of $A\,\mathrm{diag}(D)$. Divide by its sum to recover the corresponding posterior. Weight those posteriors by their respective row sums and add. Each component reduces to $D_j\sum_i A_{ij}=D_j$. The same example permits an independent variational check. For $q=(x,1-x)$ the excess of [@eq:vfe] over surprise is the divergence to this posterior. Averaging the posterior-to-prior divergences over observations yields mutual information, a different quantity from this excess.

![A Gaussian update projected onto position and bias.](../../output/figures/gnn_atlas_landscape.png){#fig:atlas_landscape width=68%}

For [@fig:atlas_landscape] set $y=(1,-\tfrac{1}{2})^\top$. Expand the joint quadratic in the exponent and complete the square. Write $J_P P=I$ and $J_R R=I$ for the two precision matrices. The posterior precision is $\Lambda=J_P+H^\top J_R H$ and its mean solves $\Lambda m^+=J_P m+H^\top J_R y$. Compare this result with [@eq:gaussian_update]. For either ellipse, select position and bias from the mean and the corresponding principal covariance submatrix. Applying its Cholesky factor to the unit circle and translating by the selected mean traces the boundary. The outline represents a fixed distance, with no implied confidence percentage.

![A difference hidden at the initial sample becomes visible to both sensors.](../../output/figures/gnn_atlas_information.png){#fig:atlas_information width=68%}

For [@fig:atlas_information], initialise the mean difference at $d$ from [@eq:oscillator]'s null-space example. At each sample, record the product with $H$ before multiplying the difference by $F$. This yields $HF^{t-1}d$ without drawing noise. The first zero and the next nonzero vector check the time convention. `tests/main/test_manuscript_atlas.py` compares the recurrence with a matrix power and tests the identity-transition counterexample.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-7-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-8-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# Notation across model families and objectives {#sec:symbols_glossary}

This glossary defines the Generalized Notation Notation (GNN) language constructs
used to specify generative models, together with the Active Inference symbols
those constructs carry across the model kinds of [@sec:model_kinds]. Definitions
follow the GNN syntax specification and the exemplar specifications distributed
with the repository — the discrete POMDP exemplars and the continuous
linear-Gaussian exemplars alike — and they align with finite and continuous formulations [@gnn2023; @dacosta2020; @parr2022; @sarkka2023].

## How written sections encode a model

A GNN file is an ordered, UTF-8 Markdown document whose level-2 headers name
required and optional sections. The strict schema validator enforces section
order, declaration grammar, and connection syntax; the constructs below are the
load-bearing sections a parser must recognize; they are catalogued in [@tbl:gnn_constructs].

| Construct | Meaning |
| --- | --- |
| `## GNNSection` | Required short identifier for the model block (no spaces, e.g. `ActInfPOMDP`). |
| `## GNNVersionAndFlags` | Required version declaration (`GNN v1` or `GNN v1.1`) with optional flags. |
| `## ModelName` | Required human-readable title of the generative model. |
| `## StateSpaceBlock` | Required block declaring every variable and matrix as `NAME[dim, …, type=…]`, one per line — the block whose declared vocabulary fixes the model's kind. |
| `## Connections` | Required edge list relating state-space variables, expressing the model's factor graph. |
| `## ModelAnnotation` | Optional free-text description of the model's modalities, factors, and assumptions. |
| `## InitialParameterization` | Optional concrete numeric values for declared matrices and vectors. |
| `## ActInfOntologyAnnotation` | Optional bindings from each variable to a CamelCase Active Inference ontology term. |
| `## ModelParameters` | Optional key-value dimensions (e.g. `num_hidden_states`, `num_obs`, `num_actions`) consumed by code generators. |
| `## Time` | Optional dynamics declaration: a time variable plus `Dynamic`/`Static`, `Discrete`/`Continuous`, and `ModelTimeHorizon`. |
| `## Equations` | Optional LaTeX-rendered formulas defining model dynamics and the relationships between declared variables; round-tripped by the semantic-fidelity gate. |
| `## Footer` | Optional closing section that terminates the file and lets a reader or parser enter it from either end. |
| `## Signature` | Optional provenance block carrying a cryptographic signature over the specification. |
| `NAME[d₁,d₂,…,type=…]` | A variable or tensor declaration; dimensions are positive integers or named references, and a `type` (`float`, `int`, `bool`) is required. |
| `A>B` | Directed (causal) connection operator: edge from `A` to `B`, e.g. `D>s` (a prior conditions a hidden state) or `F>x` (a transition matrix drives a continuous state). |
| `A-B` | Undirected (bidirectional) connection operator, e.g. `s-A` (a hidden state participates in the likelihood mapping). |
| `A>B:label` / `A-B:label` | A v1.1 annotated edge; the trailing label documents the relation and is preserved but may be ignored for structural validation. |
| `default=…` | A v1.1 declaration hint (`uniform`, `zeros`, `ones`, `eye`, `random`) supplying an initialization for a matrix or vector. |
: The GNN language constructs a conforming parser must recognize, with the meaning each carries. The first rows are the required sections that pin a model's identity, variables, and factor graph; the optional sections that follow carry parameterization, ontology bindings, timing, equations, and provenance. The operator rows are the connection vocabulary the `Connections` section is written in — directed `A>B`, undirected `A-B`, and their labeled v1.1 forms — and `default=…` supplies initialization hints. Definitions follow the GNN syntax specification and the exemplar specifications under `input/gnn_files`, and the strict schema validator enforces section order and declaration grammar before any downstream step runs. The construct vocabulary is deliberately kind-agnostic: the same `StateSpaceBlock`, `Connections`, and operator syntax declare a discrete categorical model, a continuous linear-Gaussian model, or a composed multi-agent or hierarchical one — what differs between kinds is which matrix names the block declares, as [@tbl:actinf_symbols] details. {#tbl:gnn_constructs}

## Distinguishing mathematical roles by context

In [@eq:state_space], $z_t$ is a state and $y_t$ a reading. The kernel $K_t$ advances the state and $L_t$ describes the instrument. In [@eq:filter], superscripts $-$ and $+$ mark beliefs before and after the current reading. The observation evidence $Z_t$ is a mass for discrete readings and a density for continuous ones. In [@eq:gaussian_update], $K$ without a time subscript denotes the Kalman gain. The symbol $P$ there is a covariance matrix. In the categorical equations $P(\cdot)$ is a probability law.

The exemplar specifications declare the generative-model components of Active
Inference, mapping each GNN variable to its probabilistic meaning
[@dacosta2020; @smith2022; @parr2022]. Because the notation spans model kinds,
the same letter can name different objects in different kinds — most prominently
`F`, which is the variational free energy of [@eq:vfe] in the discrete kind and
the state-transition matrix of [@eq:lgssm_state] in the continuous kind — so each
row of [@tbl:actinf_symbols] names the kind its reading belongs to and the
equation in [@sec:system_context] that fixes it. These authored cross-references
support review of agreement between the glossary and formal statement; their
consistency still requires validation when either changes.

| Symbol | Meaning |
| --- | --- |
| `A` | Discrete kind: likelihood (observation) matrix encoding $P(o \mid s)$, a column-stochastic map from hidden states to observation outcomes ([@eq:likelihood]). |
| `B` | Discrete kind: transition tensor encoding $P(s' \mid s, u)$, one column-stochastic slice per action in the canonical `B[next_state][previous_state][action]` order ([@eq:transition]). |
| `C` | Discrete kind: preference vector — log-preferences over observation outcomes that bias the agent toward preferred outcomes ([@eq:preference]). |
| `D` | Discrete kind: prior vector over initial hidden states ([@eq:prior]). |
| `E` | Discrete kind: habit vector supplying the prior over candidate policies ([@eq:policy]). |
| `s` | Discrete kind: a state value in the probability equations. A vector of beliefs over these values is a distribution. |
| `o` | Discrete kind: current observation, an outcome index within a modality. |
| `π` | Discrete kind: a candidate sequence of actions. Expected free energy and the habit prior determine its weight in the policy posterior ([@eq:policy]). |
| `u` | Discrete kind: a control action. The policy posterior induces a distribution over the current action. Continuous kind: the control input added to the state each step ([@eq:lgssm_state]). |
| `F` | Discrete kind: variational free energy, minimized during state inference ([@eq:vfe]) [@friston2010]. Continuous kind: the state-transition matrix of the linear-Gaussian model ([@eq:lgssm_state]). |
| `G` | Discrete kind: a policy's total expected free energy over the planning horizon ([@eq:efe]) [@dacosta2020]. |
| $J_{\pi,\tau}$ | Discrete kind. One future contribution to generalized free energy at a given policy and time ([@eq:gfe_future]). |
| `γ` | Discrete kind: policy precision, scaling the expected free energy term in the policy posterior ([@eq:policy]). |
| `t` | Discrete time step; the horizon $T$ bounds the product in [@eq:generative_model]. Continuous kind: the time index of the state-space model. |
| `H` | Continuous kind: observation matrix mapping the latent state to the observation ([@eq:lgssm_obs]). |
| `Q` | Continuous kind: process-noise covariance of the state evolution ([@eq:lgssm_state]). |
| `R` | Continuous kind: observation-noise covariance of the readout ([@eq:lgssm_obs]). |
| `x` | Continuous kind: the Gaussian latent state $x_t$; `x[2,1,type=float]` in the navigation exemplar declares a two-dimensional position. |
| `y` | Continuous kind: the continuous observation read out linearly from the state ([@eq:lgssm_obs]). |
| `prior_mean` | Continuous kind: prior mean $\mu_0$ over the initial latent state ([@eq:lgssm_state]). |
| `prior_cov` | Continuous kind: prior covariance $\Sigma_0$ over the initial latent state ([@eq:lgssm_state]). |
| `goal_mean` | Continuous kind: preferred state $\mu^\star$ the closed-loop controller steers toward ([@eq:closed_loop]). |
| `control_gain` | Continuous kind: scalar proportional gain $k$ on the belief error in the closed loop ([@eq:closed_loop]). |
: The Active Inference symbols a GNN specification carries, scoped by model kind and bound to the equation of [@sec:system_context] that fixes each role. Read the discrete-kind rows as the categorical generative-model tensors (likelihood, controlled transitions, log-preferences, prior over initial states, habit prior) with `s`, `o`, `π`, and `u` as the inference variables and `F` and `G` as the two free-energy functionals minimized at [@eq:vfe] and [@eq:efe]; read the continuous-kind rows as the linear-Gaussian parameterization — system matrices, covariances, Gaussian prior, and the optional closed-loop declarations of [@eq:closed_loop]. The rows where one letter carries two kind-scoped readings (`F`, `u`, `t`) are deliberate: the notation reuses a compact alphabet across kinds, and the declared matrix vocabulary of the `StateSpaceBlock` — not the letter alone — is what fixes the reading, which is exactly what the kind classification of [@sec:model_kinds] computes. Use the table as a decoding key when reading a `StateSpaceBlock`: every declared matrix name should map to exactly one kind-scoped row here, and the `## ActInfOntologyAnnotation` bindings described below are what make that mapping machine-checkable downstream. {#tbl:actinf_symbols}

## Connecting symbols to ontology terms and software

The `## ActInfOntologyAnnotation` section binds each variable to a canonical term
— `A=LikelihoodMatrix`, `B=TransitionMatrix`, `C=LogPreferenceVector`,
`D=PriorOverHiddenStates`, `s=HiddenState`, `o=Observation`, `π=PolicyVector` in
the discrete exemplars; `F=StateTransitionMatrix`, `H=ObservationMatrix`,
`Q=ProcessNoiseCovariance`, `R=ObservationNoiseCovariance`,
`prior_mean=PriorMean`, `prior_cov=PriorCovariance`, `goal_mean=PreferredState`,
`control_gain=ControlGain`, `x=ContinuousHiddenState`,
`y=ContinuousObservation`, `u=ControlInput` in the continuous exemplars — which
downstream pipeline steps use for semantic analysis and validation. The bindings
are per-kind by construction: a continuous exemplar binds `F` to
`StateTransitionMatrix`, never to a free-energy term, so the ontology layer
carries the same kind-scoped reading [@tbl:actinf_symbols] fixes by hand.
The same GNN specification feeds the project's rendering backends — including the
12 registered targets (PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, cpomdp, THRML, ngc-learn), of which the
12 render targets with execution adapters
(PyMDP, RxInfer.jl, ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, cpomdp, THRML, ngc-learn) can be selected at Step 12
subject to model-kind admission and runtime readiness — with
per-kind reach recorded as explicit statuses ([@tbl:framework_capability]) — so
that a model written once in this notation can be parsed, visualized, and
executed across the 25-step pipeline (0–24)
without restating its mathematics [@gnn2023; @heins2022; @defelice2021].

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-8-end-->
```



---



```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-9-start-->
```

---
author: "Daniel Ari Friedman"
institute: "Active Inference Institute"
subject: "Active Inference Institute"
---

# References {#sec:references}

Entries below are resolved by Pandoc from [the manuscript bibliography](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/manuscript/references.bib) at render time. `scripts/check_manuscript_tokens.py` checks that every citation key is defined there.

```{=html}
<!--template-web-source-3bdaaba019f8222820d56bc458c58de2b9a4b9d0b833b1326b00388982f89681-9-end-->
```
