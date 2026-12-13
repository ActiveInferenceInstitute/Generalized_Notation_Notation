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

Each kind is best understood through a specification that exercises it, and the corpus pairs every kind with at least one canonical exemplar. Reading one file per kind side by side makes the notation-block difference — the entire content of the taxonomy — concrete.

The discrete canonical is `input/gnn_files/discrete/actinf_pomdp_agent.md`, a fully controllable one-factor POMDP. Its `StateSpaceBlock` declares `A[3,3]`, `B[3,3,3]`, `C[3]`, `D[3]`, and `E[3]` — one observation modality, one hidden-state factor, and three actions — and every tensor of [@eq:generative_model] through [@eq:policy] is present by name: `A` carries the likelihood mapping, `B` carries the controlled transitions in the canonical column-stochastic slice order, `C` holds log-preferences, `D` the initial-state prior, and `E` the habit prior. The `Connections` section then wires the inference cycle explicitly — `D>s` conditions the initial belief, `s-A` ties states to observations, `C>G` and `E>π` feed preference and habit into policy scoring, and `π>u` closes the loop from policy to action — so the file reads as a literal transcription of [@eq:vfe] and [@eq:efe] into declared variables and edges.

The continuous canonical is `input/gnn_files/continuous/continuous_navigation.md` ([@eq:lgssm_state] through [@eq:closed_loop]). Its `StateSpaceBlock` declares no categorical tensors at all: `x[2,1]` and `y[2,1]` are the Gaussian state and observation, `F[2,2]`, `H[2,2]`, `Q[2,2]`, and `R[2,2]` carry the linear dynamics and noise, `prior_mean[2]` and `prior_cov[2,2]` fix the initial belief, and `goal_mean[2]` and `control_gain[1]` add the closed-loop control structure. The `InitialParameterization` gives the matrices numerically — identity dynamics and identity readout, diagonal process and observation noise, a prior centered on the origin, a preferred position, and the proportional gain — and the `Equations` section restates [@eq:lgssm_state], [@eq:lgssm_obs], and [@eq:closed_loop] as the model's declared dynamics. The continuous renderer can preserve the declared state coordinates and noise laws directly.

The composed kinds show their structure in their key names. `input/gnn_files/multiagent/stigmergic_swarm.md` declares `A_agent1[4,9]`, `B_agent1[9,9,4]`, `C_agent1[4]`, and `D_agent1[9]`, then repeats the block for each further agent, so the per-agent pattern that the classifier keys on is visible directly in the `StateSpaceBlock`; coordination between the agents is expressed through shared environment variables in `Connections`, not by merging the agents into one joint table. `input/gnn_files/hierarchical/hierarchical_pomdp.md` declares `A_level1[4,4]` and `A_level2[4,2]` with matching per-level transitions and priors — the `block_reset_v1` execution contract preserves those levels and resets through JAX rather than flattening this fixture or routing it through RxInfer.jl. In every case the classification is a mechanical reading of the declared names, which is the property that keeps the taxonomy honest: a file is its kind because of what it declares, not because of where it sits.

### What classification licenses a backend to do

The classification is not an annotation a report displays and forgets; it governs observable pipeline behavior at each stage that touches a model. At the render step, the per-framework receipts group outcomes into three disjoint sets — frameworks processed, frameworks failed, and frameworks unsupported — and the unsupported set is excluded from the success denominator rather than counted against it: a categorical backend facing a continuous model, or any backend facing a structural wrapper, reports a status with a reason and drops out of the rate, so a pipeline run over a mixed-kind corpus neither inflates its failures nor hides its gaps. At the execute step the same discipline applies, with skipped and degraded lanes recorded as explicit statuses. At the analysis and reporting steps, the receipts keep the distinctions legible: a continuous model whose categorical-only lanes report `unsupported` by capability reads differently from a discrete model whose continuous attempt failed, and the per-family acceptance ledger that the model-family gate writes carries those statuses per family, per backend, per step.

The governance runs in the direction the taxonomy promises: classification is computed from the parsed specification's declared fields, and composition-aware adapters must preserve the whole kind set. Source-bound render receipts, execution traces, and acceptance ledgers make their handling of those kinds auditable. A reader auditing any of those artifacts can recompute the classification from the file's declared vocabulary alone — [@tbl:model_kinds] is the key — and expect to match what the pipeline recorded, which is what makes the kind taxonomy a checkable claim rather than a documentation convention.

## Dependencies between processing steps

The pipeline is a fixed sequence of 25 numbered steps, 0–24, each a self-contained stage that consumes the artifacts of its predecessors and writes typed outputs for those that follow. Early steps parse and type-check the GNN text and validate it against the language schema; middle steps render visualizations, export the model to executable backends, and run simulations; later steps perform analysis, reporting, and downstream integration. The declared orchestration prerequisites among the steps form the directed acyclic graph shown in [@fig:pipeline]. The graph records which steps must precede others; artifact receipts separately identify source inputs and produced files, including optional enrichments.

![The 25-step GNN processing pipeline as a directed acyclic graph, arranged in rowwise topological order and colored by execution phase (legend above the nodes). Each node is the thin step orchestrator under `src/gnn/` named in [@tbl:pipeline_steps]; each arrow is a required orchestration prerequisite parsed from the Data Dependency Graph block of `src/gnn/STEP_INDEX.md`, which mirrors the live step registry. Parsing (Step 3) precedes many later steps. Optional artifact enrichments are documented separately and are not shown as required edges. The figure is generated from `src/gnn/STEP_INDEX.md` at commit `7a77b1876`; its footer restates the step count, the number of required prerequisites, and the layout rule.](../../output/figures/gnn_pipeline_dag.png){#fig:pipeline width=90%}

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

This staged design keeps the architecture modular. The implementation is organized into 45 source packages, one cluster of responsibilities per concern, and is documented across 716 documentation files so that each step's contract, inputs, and outputs are specified independently of the others. New backends or analyses attach to the graph by declaring their dependencies rather than by editing a monolith, and deterministic step ordering makes the processing sequence reproducible. Artifact receipts bind each run to its selected model sources and resolved configuration; numerical replay also depends on the backend, dependency versions, dtype, and random seed, while run identifiers and timestamps may differ. The pipeline is kind-agnostic in its plumbing and kind-aware at its edges: parsing, validation, and export operate on whatever the file declares, while the rendering and execution steps consult the classification of [@sec:model_kinds] to decide which backends a given model can reach and record, explicitly, the ones it cannot.

## The Triple Play links text, graphics and executable programs

The reason for separating a single written language from a multi-stage pipeline is the design goal GNN calls the Triple Play: one model specification, three coordinated modes of existence. The same GNN text supplies a human-readable model description, the declared state-space and factor structure for graphical visualization, and input to supported executable renderers. Source identity and validation receipts connect these representations to the authored model; runtime readiness and model-kind admission govern which simulations can execute. @fig:triple_play depicts these three faces and the shared specification at their center.

![The Triple Play: one GNN text specification (left) and its three coordinated projections (right) — the human-readable text form, graphical model visualizations, and executable simulation code. All three arrows originate at the same source box to show their shared parsed input. Source binding, parameter validation, and semantic-fidelity checks provide evidence of agreement among the projections. The executable node summarizes 12 of 12 registered render targets with implemented Step 12 execution adapters and previews three by name; execution depends on runtime readiness, admitted model kind, and a successful source-bound run receipt. Counts are producer tokens at commit `7a77b1876`, and the panel is generated by `scripts/manuscript_fig_triple_play.py`. Take-away: a model is authored once and then read, seen, and run from that single source.](../../output/figures/gnn_triple_play.png){#fig:triple_play width=70%}

Each face derives from a shared authored source. The text is the contract a researcher reads and reviews; the visualizations expose the declared factor-graph structure for inspection and communication; and the executable rendering targets inference frameworks, connecting the written specification to the discrete message-passing libraries for categorical Active Inference [@heins2022], to the reactive message-passing and probabilistic-programming engines that carry the linear-Gaussian kind, and to the broader tooling ecosystem for compositional model representation [@defelice2021]. Common source identity makes the projections traceable, while parameter values, tensor orientation, model-kind semantics, and source-bound numerical results still require validation to establish agreement. A supported model can therefore be read, seen, and run without authoring a separate specification for each purpose [@smith2022]. The Triple Play is governed per kind: renderers and executors apply the computed classification and their declared capability boundaries, and receipts distinguish successful, unsupported, skipped, partial, and failed outcomes for the selected model.
