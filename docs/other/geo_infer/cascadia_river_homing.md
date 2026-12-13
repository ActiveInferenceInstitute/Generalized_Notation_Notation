# Cascadia river homing: a GNN specification of a typed H3 model

> **Document Metadata**
> **Type**: Worked interchange example | **Audience**: Researchers, Developers | **Complexity**: Advanced
> **Cross-References**: [README.md](README.md) | [AGENTS.md](AGENTS.md)
> **Last Updated**: 2026-12-12 | **Version**: 0.2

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
establishes:

| Check | Meaning |
| --- | --- |
| Golden export | `build_geo_infer_artifact` reproduces the committed artifact, and the CLI with `--space-kind h3` reproduces it byte for byte |
| B axis evidence | The strict extractor detects `next_state, previous_state, action` from the data with no contradiction |
| Transposed literal | Writing B with previous and next axes swapped is rejected |
| Reference literals | Every A, B, D and E literal in the reference is a dyadic decimal with denominator at most 64 |
| Homeward variants | The cue, habit and blocked movement source digests match GEO. Independent 1/64 cue probabilities yield an exact 1/4096 entry. Fully stationary movement preserves all four identity slices |
| Locality | Positive transition mass only stays put or moves to an H3 neighbor at one resolution |
| Notation metadata | `derive_geo_metadata` reads `StepSeconds=21600` and `SpaceKind=h3` from the `## Time` section |
| Identifier validation | A noncanonical H3 identifier is rejected |

Run them with:

```bash
uv run --extra dev --extra geo-infer python -m pytest tests/export/test_geo_infer_cascadia.py -q
```

## Producing the artifact

The GEO-INFER example calls this exporter in its own environment:

```bash
uv run python -m gnn.export.geo_infer smith_river_homing.gnn.md \
  smith_river_homing.geo-infer.json --step-seconds 21600 \
  --space-kind h3 --state-ids smith_river_homing.state_ids.json
```

Its export record stores this repository's revision, the interpreter and
`h3` versions, and the source and artifact digests.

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

## Homeward laboratory

The reference uses committed fixtures. The laboratory adds a separate exporter
for custom models. In a GEO checkout that contains `homeward.py`, follow its
`AGENT_PROMPT.md` to install the reference runtime first. To prepare the
exporter once, run these commands from the GEO root (under uv 0.13.7).

```bash
C=GEO-INFER-ACT/examples/cascadia
.venv/bin/python "$C/homeward.py" prepare-gnn
```

Alternatively, select an existing clean checkout of the exact revision in
GEO's `.github/gnn-pair.json` and its own installed H3-enabled interpreter.

```bash
.venv/bin/python "$C/homeward.py" prepare-gnn \
  --gnn-repo ../Generalized_Notation_Notation \
  --gnn-python ../Generalized_Notation_Notation/.venv/bin/python
```

Export a design as `experiment.json` from the laboratory. Use a new output
directory and check every model pairing with fresh execution.

```bash
.venv/bin/python "$C/homeward.py" run --design experiment.json --output outputs/homeward-demo
.venv/bin/python "$C/homeward.py" check --output outputs/homeward-demo --replay
```

### Which matrix explains a step?

In the six-case teaching design, the two cue variants share the same habitat
law. The uninformative odor condition uses the same odor probabilities
(1/2, 1/4, 1/4) in every state. The uniform habit condition gives each action
weight 1/4. The blocked environment sets both upstream and turn movement
probabilities to zero. Each variant is a distinct model artifact.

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
GEO-INFER environment with this checkout's interpreter supplied explicitly.
Install the two environments with their [separate required uv versions](../../development/geo_infer_2026_09.md#independent-uv-toolchains)
first, then invoke the installed GEO interpreter directly:

```bash
cd ../GEO_INFER
.venv/bin/python GEO-INFER-ACT/examples/cascadia/cascadia_study.py \
  --gnn-repo ../Generalized_Notation_Notation \
  --gnn-python ../Generalized_Notation_Notation/.venv/bin/python \
  --output GEO-INFER-ACT/examples/outputs/cascadia_seed_study_new
```

Every condition keeps the source, H3 order, domain, emitted artifact and
exporter's revision. The study checks matrix equality against the exact
compiler and never refreshes this repository's reference golden fixtures.
Seed outcomes retain null arrivals for runs that have not reached home by
the last recorded state. Study qualification concerns runtime replay and
numerical invariants; it does not confer Lean verification.

Changing E preserves A/B/D but changes policy priors. Removing odor
information changes A and may change the exact first update; the reference
57/128 evidence and 18/19 posterior must not be copied into that condition's
claims. Export success establishes the interchange artifact, not those
theorems. A new fep_formal instance and source-bound native receipt are
required for variant proof claims. The canonical reference artifact and its
existing proof remain a separate edition.
