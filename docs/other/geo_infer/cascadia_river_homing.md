# Cascadia river homing: a GNN specification of a typed H3 model

> **Document Metadata**
> **Type**: Worked interchange example | **Audience**: Researchers, Developers | **Complexity**: Advanced
> **Cross-References**: [README.md](README.md) | [AGENTS.md](AGENTS.md)
> **Last Updated**: 2026-12-14 | **Version**: 0.4

## What the example is

GEO-INFER-ACT's Cascadia example models an adult salmon returning from the
Pacific up the lower Smith River (Del Norte County, California) to its natal
tributary, Rowdy Creek. The hidden state is one of 26 H3 resolution-8 cells
traced from measured USGS NHDPlus HR flow lines: the sea, 16 main-stem cells,
two estuary sloughs, three cells of lower Tryon Creek and four of lower
Rowdy Creek. Each six-hour step the fish senses a habitat cue and a natal-odor
cue (12 outcomes) and chooses hold, downstream, upstream or turn.

GEO-INFER renders the model as GNN v1 Markdown, this repository's strict
exporter turns it into a `gnn-geo-infer/1` artifact, and GEO-INFER-ACT
runs the current teaching example with `inferactively-pymdp==1.0.5`.
The October 12 study used 1.0.4. The separate Lean 4 instance in FEP_Formal
has its own exact inputs and proof receipts. The canonical documentation is
`../GEO_INFER/GEO-INFER-ACT/docs/cascadia_river_homing.md` in the sibling
checkout (inline path, not a link: each repository validates its own links).

## What this repository checks

The fixtures in [tests/export/cascadia/](../../../tests/export/cascadia/) are
byte copies of the GEO-INFER source, its state-ID order and the artifact this
exporter produced. [test_geo_infer_cascadia.py](../../../tests/export/test_geo_infer_cascadia.py)
checks the following properties.

| Check | Meaning |
| --- | --- |
| Golden export | `build_geo_infer_artifact` reproduces the committed artifact, and the CLI with `--space-kind h3` reproduces it byte for byte |
| B axis evidence | The strict extractor detects `next_state, previous_state, action` from the data with no contradiction |
| Transposed literal | Writing B with previous and next axes swapped is rejected |
| Reference literals | Every A, B, D and E literal in the reference is a dyadic decimal with denominator at most 64 |
| Homeward variants | The cue, habit and blocked movement source digests match GEO. Independent 1/64 cue probabilities yield an exact 1/4096 entry. Fully stationary movement preserves all four identity slices |
| Locality | Positive transition mass only stays put or moves to an H3 neighbor at one resolution |
| Notation metadata | `derive_geo_metadata` reads `StepSeconds=21600` and `SpaceKind=h3` from the `## Time` section |
| Identifier validation | The exporter rejects uppercase, duplicate and mixed-resolution H3 identifiers |
| First observation | Exact products from the exported A and D reproduce the evidence, a tied posterior and cues with zero support for both odor laws |

From the GNN root, run the full file or choose one case by its pytest ID.
Keep the `geo-infer` extra enabled. Skipped H3 tests leave the spatial
checks unverified.

```bash
uv run --frozen --extra dev --extra geo-infer python -m pytest \
  tests/export/test_geo_infer_cascadia.py -q --no-cov
uv run --frozen --extra dev --extra geo-infer python -m pytest \
  'tests/export/test_geo_infer_cascadia.py::test_homeward_export[weak_odor]' -q --no-cov
```

## Producing the artifact

To check the producer alone, use its own GNN environment. This command
writes to a fresh directory and compares the output to the reference bytes.
The explicit list of H3 cells fixes the meaning of each state index.

```bash
F=tests/export/cascadia/smith_river_homing
OUT=$(mktemp -d)
uv run --frozen --extra geo-infer python -m gnn.export.geo_infer "$F.gnn.md" \
  "$OUT/homeward.json" --step-seconds 21600 \
  --space-kind h3 --state-ids "$F.state_ids.json"
cmp "$OUT/homeward.json" "$F.geo-infer.json"
```

The artifact's `provenance.source_sha256` binds the GNN text. GEO's separate
export record adds this repository's revision, the interpreter and `h3`
versions, and the source and artifact digests. For this reference, the
source SHA-256 is `3ec03c4d1deb89e3d603395596db4b366b208fa090d0012cd0b3c048c4e7c399`.
The raw artifact SHA-256 is `8217ca5703bf7198748d490e1e18e5f9db12a9626d500d82913172d1b5885a13`.

## Why the specification is shaped this way

- **Exact probabilities.** Every probability is a power-of-two fraction, so a
  decimal literal such as `0.140625` is exactly 9/64 in binary64. The GNN
  source, the artifact and the Lean tables read identical numbers.
- **Log-preferences.** `C` is bound to `LogPreferenceVector`, matching this
  repository's interchange contract and pymdp. FEP_Formal's normalized-`C`
  denotation therefore does not apply; its Cascadia instance carries
  `softmax C` explicitly and proves the exact relation between risk plus
  ambiguity and pymdp's score.
- **State identity outside the matrices.** H3 cells are passed with
  `--state-ids` in matrix order; the source annotation documents that order
  but the exporter never infers cells from prose.

## From one cue to one action

Can the same cue become less likely without changing where the fish thinks
it is?

In **Model → Matrices**, select A at step 0 in the reference journey. A
column describes the cues a particular cell could produce. The first two
columns represent the Pacific Ocean (`88281c3663fffff`) and Smith River
(`88281c3667fffff`). D gives them probabilities 3/4 and 1/4. No other cell
has initial mass. For observed cue `o`, multiply each prior weight by
`A[o, cell]`, sum the products to get the evidence Z, then divide each
product by Z to get the posterior. These indices start at zero.

| Agent and cue | A at cells 0, 1 | Evidence Z | Posterior on cells 0, 1 |
| --- | --- | --- | --- |
| Reference, marine with faint odor (1) | 9/16, 3/32 | 57/128 | 18/19, 1/19 |
| Uninformative odor, same cue (1) | 3/16, 1/32 | 19/128 | 18/19, 1/19 |
| Reference, estuary with faint odor (4) | 3/16, 9/16 | 9/32 | 1/2, 1/2 |
| Reference, river with faint odor (7) | 0, 3/32 | 3/128 | 0, 1 |
| Either agent, any creek cue (9–11) | 0, 0 | 0 | Undefined for this prior |

In the six-case design, use process seed 7 to compare `matched_reference`
and `weak_agent_reference_process`. Both receive cue 1. Switching the agent's
odor law divides both likelihoods by three. The evidence also falls by a
factor of three, so the ratio of the two posterior weights stays the same.
Changing the environment or seed can change which cue is actually observed.

Follow the reference in **Model** at step 0.

1. **Belief update** shows the evidence and posterior for cue 1. Check cell
   0 by hand. Its joint probability is `3/4 × 9/16 = 54/128`. Dividing by
   `57/128` gives `18/19`.
2. **Policy scores** gives upstream the largest probability, about 54.72%.
   Its habit weight is 1/2. At step 26, turn has the lowest expected free
   energy but upstream still wins after habit weighting.
3. **Next move** shows how action 2 (upstream) distributes half the belief
   in each starting cell to its upstream neighbor and leaves half in place.
   At step 0 the result is `(9/19, 1/2, 1/38)` on cells 0, 1 and 2. Compare
   it with the prior at step 1.
4. **Try a cue** holds the prior fixed and leaves the recorded journey
   intact. Choose the estuary cue with faint odor for a tie, then the river
   cue with faint odor for certainty. Choose a creek cue to see why zero
   evidence prevents normalization. Creek cues have support elsewhere in
   the network.

### When identical posteriors separate

Keep the environmental process fixed at the reference law. In the six-case
design, compare `matched_reference` with `weak_agent_reference_process` at
process seed 7 and agent seed 0. The two traces start with cues
`1, 4, 4, 0, 5, 4, 4, 4, 11, 7` and nine intervening upstream moves
(action 2). The [exact filtering test](../../../tests/export/test_geo_infer_cascadia.py)
conditions on that fixed sequence. It does not simulate the agent's choices.

For a common prior, multiplying the observed likelihood by the same positive
factor at every state with prior mass changes the evidence by that factor.
Dividing by the new evidence cancels it. That explains why the two posterior
vectors agree at steps 0 through 8 even though their cue probabilities differ.

At step 9 the shared prior gives cell 9 positive mass for the first time.
For cue 7 the weak agent scales the likelihood by 2 in cell 9 and by 1/3
in the other cells contributing to this update. No single factor cancels.

| Agent | Evidence for cue 7 at step 9 | Posterior mass on cell 9 |
| --- | --- | --- |
| Reference | 7838679/13935616 | 7/2612893 |
| Uninformative odor | 3/16 | 7/435488 |

These are exact fractions for this prefix. Other cues or actions can change
when the two filters separate. A comparison of only the first posterior
would miss both the change in the first cue probability and the later
difference in state estimates.

### Three different meanings of free energy

The [Step 10 vocabulary](../../../src/gnn/ontology/README.md#free-energy-functionals)
distinguishes three functionals. The Homeward viewer uses the first two.

- **Variational free energy F** measures the fit of a belief to an observation.
  For the exact Bayesian update in this example it equals `−ln Z`. The first
  two rows have the same posterior but F increases by `ln 3` in the second.
- **Expected free energy G** scores the next six hours under each action.
  For posterior q and action a, the predicted location is `r = B[:, :, a] q`.
  The predicted cue distribution is `u = A r`. The viewer adds the risk
  `KL(u ‖ softmax(C))` and the average cue entropy under r. Lower G favors an
  action. The final choice maximizes `E[a] × exp(−G[a])`, so habit can change
  the winner. The backend reports `−G[a] + ln Σ exp(C)`. The additive term
  is the same for all actions in this model.
- **Generalized free energy** is a variational objective over policies, states
  and unobserved outcomes. Homeward makes no calculation of this quantity.
  The letter G on its Policy scores page denotes expected free energy.

## Homeward laboratory

The reference uses committed fixtures. Custom experiments require an
isolated exporter. Follow the [GEO_INFER agent prompt](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/main/GEO-INFER-ACT/examples/cascadia/AGENT_PROMPT.md)
to install Homeward, open the verified dashboard and run the small paired
experiment. For the manual commands below, keep the prompt's `LAB`,
`UV_PROJECT_ENVIRONMENT="$LAB/venv"` and `PATH` in each terminal. Use the uv
version pinned by your GEO_INFER checkout.

Choose **one** preparation route from the GEO root. For a fresh isolated
exporter, let GEO fetch the tag and check its commit.

```bash
C=GEO-INFER-ACT/examples/cascadia
uv run --no-sync python "$C/homeward.py" prepare-gnn --tools "$LAB/tools"
```

For a supplied checkout, set `GNN_REPO` to its absolute path and `GNN_PYTHON`
to its H3-enabled interpreter. Omit `--gnn-python` and its value to have GEO
install the exporter environment under `"$LAB/tools"`.

```bash
C=GEO-INFER-ACT/examples/cascadia
uv run --no-sync python "$C/homeward.py" prepare-gnn --tools "$LAB/tools" \
  --gnn-repo "$GNN_REPO" --gnn-python "$GNN_PYTHON"
```

The required exporter comes from **GEO's** `.github/gnn-pair.json`. In the
December 12 edition the tag is `v2026.12.12` at
`2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5`. A supplied checkout must be clean
at that exact commit. If it has moved ahead, keep it intact and choose the
isolated route in a fresh tools directory. The pin in this GNN checkout
points in the reverse direction, to the GEO consumer used by the paired CI
check. A successful export at a newer GNN commit alone cannot qualify it as
the pinned exporter.

Preparation re-exports the reference and compares the bytes. Inspect
`"$LAB/tools/exporter.json"` for the checkout, interpreter, tag, revision,
lock digest and versions. Keep this machine-specific record outside any
served result directory.

### Verify a small custom experiment

Use a fresh output directory. The paired design has four observations
per case, with seed 7 and one change to the environment's movement rules.

```bash
uv run --no-sync python "$C/homeward.py" run --design "$C/homeward_smoke.json" \
  --tools "$LAB/tools" --output "$LAB/smoke"
uv run --no-sync python "$C/homeward.py" check --output "$LAB/smoke" --delivery --replay
```

Require `complete`, `delivery_verified`, `current_exporter` and `replayed`
to be true. Report `environment_matches`. Expect two runs and eight total
observations. In `"$LAB/smoke/outcomes.csv"`, the reference is censored
after three intervals
and the blocked environment is unreachable. Preserve the complete producer
folder, including the ZIP and checksum. To open it in the local experiment
app, use the verified reference output path from the prompt.

```bash
"$LAB/venv/bin/python" -u "$C/homeward.py" app --reference "$LAB/reference" \
  --tools "$LAB/tools" --output "$LAB/jobs" --include "$LAB/smoke" --port 0
```

The app's READY URL is separate from the read-only server. The offline
viewer also saves a design as `experiment.json`. To run a saved experiment
from the CLI, replace the smoke design and use a new output directory in
both commands. Multi-block studies use `homeward.py study`.

### Which matrix explains a step?

In the six-case teaching design, the two cue variants share the same habitat
law. The uninformative odor condition uses the same odor probabilities
(1/2, 1/4, 1/4) in every state. The uniform habit condition gives each action
weight 1/4. The blocked environment sets both upstream and turn movement
probabilities to zero. Each variant is a distinct model artifact.

Read `exporter_status` for each model in the output of `homeward.py check`.
In the December 12 design, `reference` and the custom `no_upstream` model
use the `v2026.12.12` pin above. The `weak_odor` and `uniform_habit` presets
retain their original exports at `15abd4b52c48a94390b421c75a145ab28c47de33`.
The summary field `current_exporter` excludes these `retained_archive`
entries. If every model is a retained preset, the field is `null`.

For a mismatched pair, process A generates the cue and process B determines
which moves can actually occur. The agent uses its own A and B to update its
belief and its own C, D and E for preferences, initialization and habits.
In the blocked case, upstream from the sea gives a stay probability of 1/2
under the reference agent and 1 under the environment. This process cannot
reach home from the sea. A reachable trajectory with no arrival by step 47
instead has a censored first-arrival time. See [agent/process pairs](model_pairs.md)
for the index alignment checks.

Keep the raw artifact SHA-256 separate from the canonical JSON digest when
reviewing exports. Requalify a newer release alongside the original exporter,
checking the source bytes, ordered cells, six-hour clock, every tensor and
the deterministic reference trace. The calendar-versioned GNN distribution
continues to export the same versioned interchange schema. Keep the original
exporter identity with archived results.

## Assumption studies and proof custody

GEO-INFER's `examples/cascadia/cascadia_study.py` exports a separate exact
source and artifact for each of `reference`, `uniform_habit` and
`uninformative_odor`, then replays a declared process-seed grid. Run it in the
GEO-INFER environment with the clean pinned GNN checkout and interpreter
supplied explicitly. Read their [separate uv requirements](../../development/geo_infer_2026_09.md#independent-uv-toolchains).
Use the same GEO root and environment as above and choose a new output path.

```bash
uv run --no-sync python "$C/cascadia_study.py" \
  --gnn-repo "$GNN_REPO" --gnn-python "$GNN_PYTHON" \
  --output "$LAB/cascadia_seed_study_new"
```

Every condition keeps the source, H3 order, domain, emitted artifact and
exporter's revision. The study checks matrix equality against the exact
compiler and never refreshes this repository's reference golden fixtures.
Seed outcomes retain null arrivals for runs that have not reached home by
the last recorded state. Study qualification concerns runtime replay and
numerical invariants; it does not confer Lean verification.

Changing E preserves A/B/D but changes policy priors. Removing odor
information changes A. Compute the evidence and posterior for the
actual cue and agent as in the [first update](#from-one-cue-to-one-action).
Variant proof claims require a new FEP_Formal instance and source-bound
native receipt. The canonical reference artifact and its existing proof
remain a separate edition.
