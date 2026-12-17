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

The repository counts in this manuscript come from `scripts/z_generate_manuscript_variables.py` using the repository state at commit `c8f83c4cc`. The producer reads that commit's source surfaces directly — the step modules, the source tree, the model-family manifest, and the framework registry — together with the project's maintained ledgers, notably the Model Context Protocol tool audit (`src/gnn/mcp/audit_report.json`, itself regenerated by the test suite). From these it emits a manifest of named tokens — counts of pipeline steps and their modules, source packages and files, model families, backends, example files partitioned by model kind, tests, and tools — plus the two capability tables this manuscript injects: the model-kind table ([@tbl:model_kinds]) and the framework capability matrix ([@tbl:framework_capability]). The renderer substitutes the tokens into the prose at build time. Filesystem-derived counts are recomputed on every run; ledger-derived counts (such as the backend registry) are re-read from a fixed repository state, so a fixed repository state yields the same values, and authors are prohibited from hard-coding any number that has a corresponding token. This makes the manuscript a faithful, regenerable description of the system it documents: when the 25-step pipeline, the 12 rendering backends, or the 40-file example corpus change — or when the discrete-to-continuous exemplar balance shifts — the reported numbers change with them on the next build, and `scripts/check_manuscript_tokens.py` fails the build if a section reintroduces a literal that a token already owns.

### Processing large collections in bounded batches

Parsing/serialization and type checking accept an explicit per-step file-worker limit. Spawned processes compute file outcomes while the parent owns publication in the frozen model-selection order. Admission retains source identities and rejects noninteger or out-of-range limits before output setup. Scheduling and publication check cancellation and the run deadline, and abnormal process completion triggers cleanup of the owned children. Independent pipeline-step concurrency has a separate limit, so concurrently running steps may each create a file pool; neither setting specifies CPU affinity or a global operating-system quota. The default remains serial because worker startup and serialization can exceed the cost of processing small files. Profiling records unprofiled wall times, separate parent and terminated-child CPU times, runtime/source/input identities and the PIDs that actually return results; deterministic traces describe their calling thread rather than unobserved worker internals.
