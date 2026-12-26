# fep_formal

**Repository**: [`ActiveInferenceInstitute/fep_formal`](https://github.com/ActiveInferenceInstitute/fep_formal)
· **Default branch**: `main` · **Source pin checked**: 2026-12-25.

## What it models

FEP_Formal develops mathematical statements about inference and dynamics.
Its GNN bridge assigns Lean interpretations to finite and continuous
model documents. For each result, distinguish what was assumed about
the state and observation laws from what Lean checked about their
representation.

## GNN specification

- The current FEP_Formal documentation routes the bridge through
  [Integrations](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/docs/integrations/README.md)
  and the [GNN bridge program](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/docs/design/gnn-bridge/README.md).
- Bridge contract: `docs/design/gnn-bridge/bridge-contract.md`; design notes
  `docs/design/gnn-bridge/direction-1-lean-to-gnn.md` and
  `direction-2-gnn-to-lean.md`.
- Lean modules: `lean/FepSketches/gnn_denotation.lean`,
  `gnn_denotation_continuous.lean`, `gnn_document.lean`,
  `gnn_render_statements.lean`.
- Bridge work packages: `specs/gnn-bridge-p1-finite-spike/`,
  `specs/gnn-bridge-p3-certificates/`, `specs/gnn-bridge-p4b-continuous-emission/`.

## Pinned GNN revision

The bridge source pin records a separately qualified content-hash pair.

- `specs/gnn-bridge-w1-bridge-operations/syntax-pin.json` records SHA-256
  hashes for GNN's `docs/gnn/gnn_syntax.md` and
  `src/gnn/pipeline/step_registry.py`.
- [`specs/gnn-bridge-w2-source-custody/source-pin.json`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/412d063387465464a10ebfe2beb2e3b471e2c48d/specs/gnn-bridge-w2-source-custody/source-pin.json)
  binds six GNN files at `16188499178b1c6249eb16315900a8961108b850`. They are
  `pyproject.toml`, `uv.lock`, `src/gnn/main.py`, `docs/gnn/gnn_syntax.md`,
  `src/gnn/pipeline/step_registry.py` and `docs/other/fep_lean/bridge-contract.md`.
  The field `fep_lean` binds 321 FEP files at `0e32b259fee25c537d9a9d9d49ad995cee2163a8`.
  Both repositories rewrote their history on 24 December 2026. See
  [the GNN commits before the rewrite](../development/interop.md#commits-before-the-history-rewrite).

The [reciprocal pin](../../.github/fep-lean-pair.json) points to
`412d063387465464a10ebfe2beb2e3b471e2c48d`, the merge of [FEP PR #458](https://github.com/ActiveInferenceInstitute/fep_formal/pull/458).
Its [Q7 record](https://github.com/ActiveInferenceInstitute/fep_formal/blob/412d063387465464a10ebfe2beb2e3b471e2c48d/specs/gnn-bridge-q7-continuous-ou-proof/README.md#rewritten-history-renewal-2026-12-25)
names the [hosted Lean run](https://github.com/ActiveInferenceInstitute/fep_formal/actions/runs/51875888436)
that compiled and checked the static proof for this pair. The run's artifact
holds the receipt until 26 March 2027. The proof checks 12 statements
about binary64 coefficients and real-arithmetic prediction bounds for a
scalar Ornstein–Uhlenbeck process. Moving the source reference changed
neither the rendered JAX program nor its Lean probe. Executing the program
and bounding the error of an entire trajectory require separate evidence.
The [prediction example](../gnn/advanced/ou_prediction.md) compares two
seeded runs against direct Gaussian conditioning. A transition sign error
can change the mean while preserving every reported variance.
The [verifier](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/src/fep_formal/verification/lean_verifier.py)
cleans up the temporary file created by each call. An overlapping
verification can use its own probe in the same directory.

### How far should a future belief move?

The [finite-channel example](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/mathematical-foundations/channel-descent.md)
holds the forecast, preferences and observation channel fixed. With a perfect
sensor and uniform forecast and preferences, a full exponential update
alternates between state probabilities 0.9 and 0.1. A half step reaches 0.5.
For a general finite channel under the stated support assumptions, the
[Lean supplement](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/mathematical-foundations/ChannelDescent.lean)
bounds the KL divergence **from a supplied minimizer to the new belief**
by half its previous value. The objective gap has a different bound.
This result concerns one future contribution to generalized free energy.
The [generic JAX action rule](../gnn/implementations/jax.md#expected-free-energy-mechanics)
solves a separate decision problem.

### What changes when the agent recomputes information gain?

The [one-step proof](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/robust-policy-margins/InformationMargins.lean)
recomputes the information term under each candidate belief. With fixed
transition and sensor tables, each action's score splits into a linear
expectation and a KL divergence between its new and baseline outcome laws.
The bound requires positive preferences and positive baseline probabilities
for every outcome of each action. Sparse transitions can satisfy this
condition even when a given sampler requires every transition to be positive.

In the [binary calculation](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/robust-policy-margins/check_information.py),
a perfect sensor observes the state after either preserving it or drawing
a new state from (0.75, 0.25). Starting at (0.5, 0.5) with uniform preferences,
preservation wins throughout the ball of total variation radius 0.18.
At radius 0.19 the bound is inconclusive. The first tie is at 0.25.
Freezing information gain would predict a constant gap of about 0.1308 nats.

### Fixed policy losses

[FEP PR #352](https://github.com/ActiveInferenceInstitute/fep_formal/pull/352)
covers the case where the losses are fixed.

The [policy margin study](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/robust-policy-margins/README.md)
asks how far the predictive law can move before a fixed pair of policies
ties. Two examples start with the same gap and the same range of loss
differences. Their first ties occur at total variation distances of 0.30 and
0.20. The difference is how much probability can leave the state with the
largest advantage. The [Lean proof](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/robust-policy-margins/PolicyMargins.lean)
establishes the exact worst gap over a closed ball. The result is exact for fixed losses.

[FEP PR #351](https://github.com/ActiveInferenceInstitute/fep_formal/pull/351)
addresses feasibility of the probabilities themselves.
The [probability column study](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/column-correction/README.md)
gives an exact test for a proposed uniform tolerance. Keep structural zeros
fixed. Sum the allowed lower endpoints, clipping at zero, then sum the
upper endpoints. A unit-mass column exists if and only if the first sum
is at most one and the second is at least one. This result does not
select a rounding convention. The timed categorical renderer continues
to require unit mass exactly.

The [choice study](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6dd7e649aca3bd093f94d8c0f5c8bf95920bbe7d/specs/choice-conditioning/README.md)
proves when a recorded choice changes the predicted score. A binary example
has a payoff that loses at both endpoints yet wins strictly for report
informativeness between 1/3 and 5/9. The channel preserves the marginal
frequency of each report throughout.

An action index in [a controlled sensor](active-inference-power.md) selects
a likelihood. An observed choice can also update the state weights. These
operations agree for all state payoffs exactly when the choice probability
is constant on the support of the prior, assuming positive choice mass.
The [fixed-trace RxInfer profile](../../src/gnn/render/rxinfer/README.md)
implements both forecasts. Its [test models](../../tests/render/fixtures/timed/)
include equal-width axes whose roles and time offsets matter even when
their shapes coincide.

[FEP PR #349](https://github.com/ActiveInferenceInstitute/fep_formal/pull/349)
addresses a different question.
The [factorized model](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6c1e652ef083f0706807a798ab5c98b96acc8f45/specs/gnn-factor-order/README.md)
has an exact criterion for representing a likelihood on fewer factors.
Given a joint state, a lawful table has a unique lawful restriction exactly
when its columns agree on states with the same selected coordinates.
The same replay checks singleton habits, log scores and explicit ontology bindings.
The opt-in proof leaves the bridge inputs unchanged.

[FEP PR #348](https://github.com/ActiveInferenceInstitute/fep_formal/pull/348)
isolated the Gaussian precision probe.
The serial Gaussian test now writes its temporary module outside the build
directory. This preserves the compiled import authenticated by the Q7 receipt.
The
[paired custody procedure](../development/fep_lean_paired_revision.md) governs
qualification after an owner file changes.

The registry's published baseline is [GNN v6.0.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v6.0.0)
at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.
The earlier 5.4.0 pair retains its evidence in
[FEP PR #295](https://github.com/ActiveInferenceInstitute/fep_formal/pull/295)
and [FEP PR #297](https://github.com/ActiveInferenceInstitute/fep_formal/pull/297).

Earlier v5.3.0 observation: [FEP PR #285](https://github.com/ActiveInferenceInstitute/fep_formal/pull/285)
records the local qualification for the source pair at
`8db7dab691a9707854f7aa9622b3e2c269383332`.

The [v5.2.1 source pair](https://github.com/ActiveInferenceInstitute/fep_formal/pull/279)
bound GNN producer `727fd8eb963dc046401f1b6ad232c0faa49c78e6` and accepted companion
`9590a959d3bad589d42e662a15137f9a353a1c1d`. Its proof remains tied to those revisions.

The earlier v5.2.0 qualification at `9cef72a7bb8ce8f692cb47332446d1bdd73456f1`
bound producer `1e3235b06aab576369a522b1dd330692e0457390` and
the earlier companion `440bcaa0eeb4f7948b774ef9c118f83adbb61719`.

## Factorized Lean foundation

FEP_Formal separately merged `FEP.GnnFactorized` at
`2dfd5605aeeddd3f893e0a98f7a7f144528e30e3`. `FactorizedConforms`
checks a document against declared factor and modality carriers and lawful
payload tables. The native proof establishes that lawful components yield a
lawful joint payload and verifies the two-Boolean-state-factor exemplar. The
result concerns the Lean payload and document declarations. GNN's Step 12
admission continues to follow the `verify-document` bridge contract. [FEP_Formal #284](https://github.com/ActiveInferenceInstitute/fep_formal/pull/284)

The [factor order study](https://github.com/ActiveInferenceInstitute/fep_formal/tree/9f5fb10d8fc0d1049e4bddac73f76f2ccf27efd3/specs/gnn-factor-order)
shows why matching dimensions can miss a duplicated label. In a two-factor example
with equal axis lengths, a repeated label loses one state coordinate. Reversing
the labels while keeping the tuple fixed changes its prior probability from
3/8 to 1/8. Reindexing the tuple with its labels preserves all five joint laws
and the predicted outcome distribution. This optional check applies to full
factor lists. It leaves document admission unchanged.

## Conformance and validation evidence

- [FEP PR #347](https://github.com/ActiveInferenceInstitute/fep_formal/pull/347) refreshes the lock file and the
  [Q7 native receipt](https://github.com/ActiveInferenceInstitute/fep_formal/blob/9f5fb10d8fc0d1049e4bddac73f76f2ccf27efd3/specs/gnn-bridge-q7-continuous-ou-proof/native_receipt_20261212_fep68cf757_gnnaaa1976.json).
  The receipt covers 26 modules and 12 theorem signatures for the static
  artifact. The six GNN source files have the same hashes as in
  [GNN PR #595](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/pull/595).
- [FEP PR #346](https://github.com/ActiveInferenceInstitute/fep_formal/pull/346) adds separate
  [variance bounds and a filtering experiment](https://github.com/ActiveInferenceInstitute/fep_formal/tree/9f5fb10d8fc0d1049e4bddac73f76f2ccf27efd3/specs/ou-filter).
  After the first unit-noise update, each successive prediction and update
  reduces the variance difference to at most 1/25 of its previous value
  in this scalar model. The numerical residual checks cover 24 recorded prefixes. They do
  not establish a bound for arbitrary floating-point runs.
- [FEP PR #342](https://github.com/ActiveInferenceInstitute/fep_formal/pull/342) records the previous pair's Q7 render and
  Lean 4.36.0 compilation of 26 FEP modules and 12 theorem signatures. Its [native receipt](https://github.com/ActiveInferenceInstitute/fep_formal/blob/3535423e5b5b9d1efd978215052925ee312e932c/specs/gnn-bridge-q7-continuous-ou-proof/native_receipt_20261212_fep0f1e034_gnnaaa1976.json)
  covers static binary64 coefficient approximation and real-arithmetic
  prediction bounds. It records no runtime execution verification.
- [FEP PR #299](https://github.com/ActiveInferenceInstitute/fep_formal/pull/299)
  retains the earlier pair's Q7 render and [native receipt](https://github.com/ActiveInferenceInstitute/fep_formal/blob/d540ae9c7cef44715394f771765cdf4d347f40fd/specs/gnn-bridge-q7-continuous-ou-proof/native_receipt_20261201_fep0709496_gnn3f507ea.json).
- When CI is enabled, the `gnn-conformance` job publishes the
  `gnn conformance (pinned)` context. Its `bash scripts/gate.sh gnn` arm runs
  the pinned importer, read-only checks on committed Q5, Cascadia and GEO
  notation artifacts, the retained runner validator and its tests, and the GNN
  composition tests. The job classifies Markdown-only pull requests outside
  publication inputs and skips the check arm for eligible changes.
  [Workflow at the documentation refactor](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6ac608337c99a198d9f5ecb970031e8c89bff3fa/.github/workflows/ci.yml)
- `docs/pin_audit.py` (run in `ci.yml` as "Require the newest stable Lean-Mathlib
  release pair" and in the scheduled `pin-audit` job of `lean-latest.yml`)
  audits the Lean toolchain, Mathlib revision and model pins in project
  markdown. It does not audit the GNN syntax pin and is not bridge evidence.
- `uv run --frozen --no-sync fep-formal bridge status --gnn-root /path/to/gnn`
  compares the retained pin against the explicitly selected GNN checkout. The
  FEP_Formal compatibility entry point is
  `specs/gnn-bridge-w1-bridge-operations/bridge_status.py`.
- Dispatch-only: `.github/workflows/source-pair-qualification.yml` job
  `qualify-source-pair` takes explicit `fep_revision` and `gnn_revision` inputs
  (40-character lowercase hex) and validates them when the workflow runs.
- Earlier [FEP PR #278](https://github.com/ActiveInferenceInstitute/fep_formal/pull/278)
  records local source-binding, finite and continuous emit checks, the Q7
  render, portability checks on four Python runtimes, and fresh Lean
  compilation of 12 Q7 theorem signatures. The independent receipt check
  passed on the frozen source pair. [FEP PR #276](https://github.com/ActiveInferenceInstitute/fep_formal/pull/276)
  retains evidence for the earlier pair.
- The two copies of the bridge contract are not byte-identical: the GNN mirror
  hashes `66ca4b50…` and the canonical `fep_formal` copy `8bfa57cb…`, differing
  only in the two table rows that name the canonical and the mirror copy. The
  bridge's own mirror check (`fep_formal.bridge.operations`) strips those two
  rows before comparing.
- Recorded bridge runs exist under `specs/gnn-bridge-p1-finite-spike/`
  (`gnn_output`, `gnn_output_run1_annotated`, `gnn_output_run2_accepted`) with
  Step 5 type-checker output.
- On the GNN side, the paired custody procedure is
  [../development/fep_lean_paired_revision.md](../development/fep_lean_paired_revision.md)
  and the mirrored contract is [../other/fep_lean/bridge-contract.md](../other/fep_lean/bridge-contract.md).

## Verification limits

The receipt records local qualification for the frozen pair. Run the read-only
status command from that FEP_Formal checkout to verify the bound source files.
Workflow status and native results for other revisions require their own
evidence.
