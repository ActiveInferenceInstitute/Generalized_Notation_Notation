# Downstream registry — repositories that apply GNN

Who already uses Generalized Notation Notation (GNN), what they model, which GNN
revision they pin, and where their conformance evidence lives. Each model or
bridge entry links to an evidence page. The pin-only entries link to their
own repositories and conformance definitions.

This registry covers 52 public repositories. The JSON snapshot dates the
last comparison with their default branches. Of the 48 active repositories,
42 use a release pin or
dependency on [GNN 6.0.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v6.0.0)
at `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`. Two of the 42,
[Active_Inference_Ontology](active-inference-ontology.md) and
[ActiveInferenceImplementations](active-inference-implementations.md), still name
the former commit `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.
[Power](active-inference-power.md) and
[GEO_INFER](geo-infer.md) use
[GNN 2026.12.12](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v2026.12.12)
at `20989d4af4b57e8afcce95bf1106c8ccf980c253`. Two use file hashes.
[FEP_Evolution](fep-evolution.md) binds 19 files at GNN 6.0.0.
[FEP_Formal](fep-formal.md) binds six files at a separately qualified
source revision. Its reciprocal pin identifies the FEP merge that carries
the proof receipt. [The seven companion projects](#gnn-companion-projects)
include a separate commit-pinned scientific dependency in Categorical
and a viewer that reads execution receipts without installing GNN.

The four archived repositories retain their declared revisions. GEN24
uses v6.0.0 and the other three use v5.1.0. The [JSON registry](importers.json)
marks each archived row and records each repository's pin mechanism.

The [source manifest for this commit](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/56024aa2ba7a07864eb9c985df2d23dc1914392d/interop/v6.0.0-fe5f9cc0-source-manifest.json) is
[in this repository](../../interop/v6.0.0-fe5f9cc0-source-manifest.json) with SHA-256
`1b11d90e06f1580e8a99b276fd5861ddb5b3c73d80bdd4352d2f3543ec5335b7`. It lists the
same file digests as the manifest released with v6.0.0.

On 24 December 2026 the history of this repository was rewritten, and each
release tag moved to a new commit with the same files. A pin that still names
the earlier commit is valid. The registry check reports it as
`pin-commit-former` until the repository moves it, and accepts it for archived
repositories. See [the table of former and current commits](../development/interop.md#commits-before-the-history-rewrite).

| Repository | What it models | GNN specification | Pinned GNN revision | Conformance / validation evidence | Evidence categories |
| --- | --- | --- | --- | --- | --- |
| [active_inference_language_model](active-inference-language-model.md) | Explicit discrete language stack in pymdp, letters through document position | `gnn/models/L1_letter.gnn.md` … `L6_narrative.gnn.md`; AILM-side contract `gnn/SPEC.md` | `v6.0.0` · `fe5f9cc0` in [`gnn/upstream.json`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/b88b576d6a74f5372f918a1b6438bc3ab07a6c27/gnn/upstream.json) | CI job key `gnn-interop`, display `gnn conformance (pinned)`; `scripts/verify_gnn_release.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [GEO_INFER](geo-infer.md) | Geospatial active inference monorepo (H3 topology, place and risk models) | Interchange contract `GEO-INFER-ACT/docs/gnn_interchange.md`; example `GEO-INFER-ACT/examples/cascadia/data/smith_river_homing.gnn.md` | `v2026.12.12` · `20989d4a` in [`.github/gnn-pair.json`](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/902fa5ff2e7c4d66fe0de24fa7bdac35e79ea000/.github/gnn-pair.json) | Workflow `Paired GNN interchange` job key `interchange`: `gnn conformance (pinned)` on Python 3.12 and `gnn interchange (3.11)` on Python 3.11; `GEO-INFER-TEST/validate_gnn_interchange.py` | `reference`, `source_pin`, `conformance`, `paired_interchange` <!-- evidence_categories: reference, source_pin, conformance, paired_interchange --> |
| [COGANT](cogant.md) | Translates Python, JavaScript and TypeScript codebases into GNN state-space models; reverse synthesizer | Format docs `cogant/docs/theory/gnn_format.md`; emitted models `cogant/examples/zoo/*/model.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/COGANT/blob/b612789df0f7fd9ef30ccef4b1aff81f352af39d/.github/gnn-pin.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`) runs the shared reader and the upstream bridge probe; default-branch admission merged in PR #23. The 5.0.3 compatibility receipt records an earlier revision. | `reference`, `source_pin`, `conformance`, `installed_import`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, installed_import, cli_invocation --> |
| [active_inference_battleship](active-inference-battleship.md) | GNN-based active inference for Battleship with a playable dashboard | `models/battleship.gnn.md`; contract table `docs/GNN_SPECIFICATION.md` | `v6.0.0` · `fe5f9cc0` in [`models/gnn.pin.json`](https://github.com/ActiveInferenceInstitute/active_inference_battleship/blob/57b17725d97420204a94e785e1a656f21c0f1a8a/models/gnn.pin.json) | `bun run model:check`; `scripts/contract.ts`, `scripts/parse_gnn.py`; CI job `model-check` (`gnn conformance (pinned)`) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [policy_entanglement](policy-entanglement.md) | Mean-field deformation framework for multi-stream policy ensembles | `gnn/bernoulli_toy.gnn.md`, `gnn/k_stream_ensemble.gnn.md`, `gnn/production_ensemble.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`gnn/upstream.json`](https://github.com/ActiveInferenceInstitute/policy_entanglement/blob/ad329a2d738d12e799c193f45fa960b7f165d014/gnn/upstream.json) | `tests/test_gnn_validation.py`, `tests/test_gnn_upstream_conformance.py`; CI job `gnn-conformance` (`gnn conformance (pinned)`) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [active_fractal_rabbit](active-fractal-rabbit.md) | Closed-loop active inference over synthetic waypoint data (claim boundary: synthetic-only) | `models/single_factor_reference.gnn.md`, `models/factorial_latent_mode.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/371dc928b6262dedcdb4dbe8a6faec8a2b3a6068/.github/gnn-pin.json) | CI job `gnn-conformance` invokes `./run.sh gnn`, which runs the shared reader and `tests/test_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Active_Cardference](active-cardference.md) | Deck-generic card-game engine with GNN-specified active inference agents | `specs/kuhn_aif_p1.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`specs/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/e0561bd7d4693c5d21c2112cead70e2f5dd5d636/specs/gnn-pin.json) | CI job `test` (`gnn conformance (pinned)`), step "GNN conformance against the pinned parser" (`./run.sh gnn`); `scripts/validate_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Active_Chessference](active-chessference.md) | Chess and chess-variant agents as GNN generative models (*Chess as Generative Models*) | 14 specifications listed in `spec_files`, e.g. `src/gnn_chess/models/hexapawn_m0_white.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/12dfe164356a2a98862e98ad00931a4cf25299b9/.github/gnn-pin.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`) runs `./run.sh gnn` (arm defined in `scripts/gate.py`) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [fep_formal](fep-formal.md) | Lean 4 catalog of FEP, active inference and Bayesian mechanics theorems | Bridge contract `docs/design/gnn-bridge/bridge-contract.md`; Lean `lean/FepSketches/gnn_document.lean` | Content hashes in `specs/gnn-bridge-w1-bridge-operations/syntax-pin.json` and `specs/gnn-bridge-w2-source-custody/source-pin.json`, with six GNN owner files at `aaf21d32` | FEP `1e4514ee` includes `scripts/gate.sh gnn`, `tests/test_gnn_bridge_operations.py` and the [Q7 native receipt](https://github.com/ActiveInferenceInstitute/fep_formal/blob/1e4514ee4c3319269f52f9764df3c23f25732f97/specs/gnn-bridge-q7-continuous-ou-proof/native_receipt_20261214_fep717a227_gnnaaf21d3.json) from [FEP PR #383](https://github.com/ActiveInferenceInstitute/fep_formal/pull/383). The hosted `source-pair-qualification.yml` is manually dispatched. | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [fundamentals](fundamentals.md) | Python companion to *Fundamentals of Active Inference* (Namjoshi, MIT Press 2026) | `specs/weather_pomdp.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`specs/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/67e2222259420cb92e6a49188b4f4c579a40dd66/specs/gnn-pin.json) | CI job `gnn-conformance`; `tests/test_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [cognitive](cognitive.md) | Discrete and continuous active inference package plus a knowledge vault | `specs/discrete_variational.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`specs/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/cognitive/blob/e52338901d12668faf23b96526ae48c2955234fa/specs/gnn-pin.json) | CI job `gnn-conformance`; `code/tests/test_gnn_conformance.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [ActiveBlockference](active-blockference.md) | CPU-oriented active inference for radCAD/cadCAD grid simulations | `specs/gridworld_3x3.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`specs/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/25123f1f6edca50e5a0910be28a497ecbf3b82ab/specs/gnn-pin.json) | CI job `gnn-conformance`; `tests/test_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [GEN24](gen24.md) | Archived public repository for synthetic domain material generation. GNN enters through the NHIM module. | `NHIM/nhim_inquiry_agent.gnn.md` | `v6.0.0` · `574a43ed` in [`NHIM/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/GEN24/blob/9ccd643ed58e5315fa173cdd8bcc823b63ded733/NHIM/gnn-pin.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`) fetches the pin and validates the spec; `scripts/validate_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [CEREBRUM](cerebrum.md) | Case-enabled reasoning engine with Bayesian representations | `models/case_conditioned_active_inference.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/dd916e7883e0eb2870be102c356ac902cfdb6cce/.github/gnn-pin.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`); `tests/core/test_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Biofirm](biofirm.md) | Ecological control and bioregion decision analysis with a pymdp controller | `models/biofirm_ecosystem_variable.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Biofirm/blob/a9a0969d5a0c5155300d2d2c8b3fcfccf0329fd2/.github/gnn-pin.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`); `tests/test_gnn.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Active_InferAnts](active-inferants.md) | Multi-language active inference framework (ant-colony multi-agent simulation) | `gnn/gaussian_agent.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`gnn/upstream.json`](https://github.com/ActiveInferenceInstitute/Active_InferAnts/blob/0ee793f9312125171f4e4aac0c4df01b4df5b7f4/gnn/upstream.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`); `tests/test_gnn_conformance.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [ActInf_RxInfer](actinf-rxinfer.md) | RxInfer.jl examples for coin bias and static perception | `specs/coin_flip.gnn.md`, `specs/static_perception.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`specs/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/5e3007f3339590ffc8df5e1b4acbf81a89b37390/specs/gnn-pin.json) | CI job `gnn-conformance`; `scripts/validate_gnn_spec.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Active_Skillference](active-skillference.md) | Micro-learning platform whose prerequisite graph rests on a discrete agent | `gnn/discrete_active_inference_agent.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`gnn/upstream.json`](https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/6d0768ab93a6aef12441639e58ae0fdcb467be5d/gnn/upstream.json) | CI job `gnn-conformance` in `gates.yml` (`gnn conformance (pinned)`); `tests/test_gnn_conformance.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [ActiveInferenceImplementations](active-inference-implementations.md) | Educational RxInfer.jl notebooks: mean-field variational message passing | `specs/normal_vmp.gnn.md` | `v6.0.0` · `574a43ed` in [`specs/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/36f0fa292cf303c6c8beaad6052c44985237a4f2/specs/gnn-pin.json) | `GNN conformance` step in the `gate` job invokes `./run.sh gnn` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [active_inference_power](active-inference-power.md) | Statistical-power simulations for adaptive studies with an embedded agent | `models/reference_action_loop.gnn.md`, `models/sequential_evidence_agent.gnn.md` | `v2026.12.12` · `20989d4a` in [`models/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/f872d209ca83bdb790af941c13a626ee97565e22/models/gnn-pin.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`) runs `./run.sh gnn` for pointer, types, runtime tensors and parser digests | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [ants](ants.md) | Ant-colony foraging in a T-maze (code for *Active Inferants*, 2021) | `gnn/ant_colony_foraging.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`gnn/upstream.json`](https://github.com/ActiveInferenceInstitute/ants/blob/791cb0d11275c8298b7be2bfec49c07d3492bab4/gnn/upstream.json) | CI job `gnn-conformance` (`gnn conformance (pinned)`); `tests/test_gnn_conformance.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [on_policy_distillation](on-policy-distillation.md) | On-policy distillation formalized as active inference: three small models | `gnn/bernoulli_toy.gnn.md`, `gnn/graph_world.gnn.md`, `gnn/si_tmaze.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`gnn/upstream.json`](https://github.com/ActiveInferenceInstitute/on_policy_distillation/blob/bcaad09298f11ad76c041c398f67f55c290fc363/gnn/upstream.json) | CI job `release-gate` (`gnn conformance (pinned)`); `tests/test_gnn_upstream_conformance.py`, `tests/test_gnn.py` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [pymcp](pymcp.md) | Model Context Protocol and REST surface over PyMDP; GNN enters as a 3x3 gridworld reference test instance | `models/gridworld_3x3.gnn.md` | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/pymcp/blob/5b7e8f4fd6ba05b62f77681ea9d2217966f67644/.github/gnn-pin.json) | CI job `gnn-conformance` publishes `gnn conformance (pinned)` and installs exactly the pinned revision before parsing the sketch; `.github/workflows/ci.yml` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Active_Fedference](active-fedference.md) | Robust federated active inference research project (FedGVI-style generalized variational inference, discrete-categorical) with a reproducible manuscript and evidence pipeline; one standard GNN model and four project extension documents | `src/fedference/models/sentinel.gnn.md`; the moving-observer, hierarchy, hybrid-tracking and FedGVI-sites documents are Fedference extension payloads (`*.fed.md`, `*.fed.ir.json`), not GNN specifications | `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Active_Fedference/blob/c03b910075d80c7dc52122f21c90830d24154720/.github/gnn-pin.json) | CI job `gnn-shard` publishes `gnn conformance (pinned)` and qualifies the importer pin separately from the locked runtime revision (PR #35); `.github/workflows/ci.yml` | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |

## GNN companion projects

The seven companion packages share the [2026.12.12 release date](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v2026.12.12).
Their reader requirements differ. Five retain the v6.0.0 conformance baseline
across ten declared specifications. Connector and Router also accept the
[calendar release reader](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/20989d4af4b57e8afcce95bf1106c8ccf980c253).
Categorical records an independent dependency revision. Viz consumes the
outputs of other packages and checks their data contracts locally.

| Repository and release | Purpose | Inputs and evidence | Reader provenance | Reproduction | Evidence categories |
| --- | --- | --- | --- | --- | --- |
| [gnn-models](https://github.com/ActiveInferenceInstitute/gnn-models/releases/tag/v2026.12.12) | Model catalog and exact reference trajectories | Four models, including the controlled two-observation example | [v6.0.0 pin](https://github.com/ActiveInferenceInstitute/gnn-models/blob/a4e74dcb185fa0f19eaa252b61d41923327273df/.github/gnn-pin.json) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-models/blob/3e236dabc410786703ee29883705f4748fa57ff5/.github/GNN.md) | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |
| [gnn-categorical](https://github.com/ActiveInferenceInstitute/gnn-categorical/releases/tag/v2026.12.12) | Discrete models as coherent theories | Scientific dependency at [`9c8c9a21`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/9c8c9a21732c0e705ae64fae0972fb0f836e4676). Its tests read the authored Markdown models | [Source revision](https://github.com/ActiveInferenceInstitute/gnn-categorical/blob/b4f25e305cd80878e9aad0e7207aa2debab66447/pyproject.toml) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-categorical/blob/b4f25e305cd80878e9aad0e7207aa2debab66447/.github/GNN.md) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [gnn-connector](https://github.com/ActiveInferenceInstitute/gnn-connector/releases/tag/v2026.12.12) | Translation with explicit conversion losses | [Two-action bandit](gnn-connector.md). The additional calendar reader reproduces six exports | [v6.0.0 pin](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/cf73d4436267af64896652504232f318641ed59d/.github/gnn-pin.json) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/a7c3602ae0ef124a9cd71c04d8b4678e56bb89d3/.github/GNN.md) | `reference`, `source_pin`, `conformance`, `cli_invocation`, `installed_import` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation, installed_import --> |
| [gnn-execute](https://github.com/ActiveInferenceInstitute/gnn-execute/releases/tag/v2026.12.12) | Native filtering with PyMDP and RxInfer | Asymmetric and controlled observations | [v6.0.0 pin](https://github.com/ActiveInferenceInstitute/gnn-execute/blob/b8a369f5dc90f86525579f70eb518520dc7725d0/.github/gnn-pin.json) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-execute/blob/1687fa6d6963685c887370047452b58dc7547171/.github/GNN.md) | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |
| [gnn-router](https://github.com/ActiveInferenceInstitute/gnn-router/releases/tag/v2026.12.12) | Model records and routed messages | One beacon model with three recorded reader profiles | [v6.0.0 pin](https://github.com/ActiveInferenceInstitute/gnn-router/blob/4bc89254f380591f10b61a974ebbc7ecc3949e05/.github/gnn-pin.json) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-router/blob/25ac676acc40372c6cc1489cf36773a545638303/.github/GNN.md) | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |
| [gnn-orchestrate](https://github.com/ActiveInferenceInstitute/gnn-orchestrate/releases/tag/v2026.12.12) | Replayable multiagent execution | Beacon and relay acceptance workflow | [v6.0.0 pin](https://github.com/ActiveInferenceInstitute/gnn-orchestrate/blob/24429f97aec369dde4f90f9b02a5b2f02af40fd7/.github/gnn-pin.json) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-orchestrate/blob/862a380be18fb03fae1d0966a8d2d95cb5dbb3d8/.github/GNN.md) | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |
| [gnn-viz](https://github.com/ActiveInferenceInstitute/gnn-viz/releases/tag/v2026.12.12) | Offline plots and tables | Execution receipts, traces and disclosed beliefs. Reader identity comes from the producer | [Receipt provenance](https://github.com/ActiveInferenceInstitute/gnn-viz/blob/18b2dbd90b85b1cb1ea4820c7caf01fdbeff9c40/examples/README.md) | [Local verification](https://github.com/ActiveInferenceInstitute/gnn-viz/blob/18b2dbd90b85b1cb1ea4820c7caf01fdbeff9c40/.github/GNN.md) | `reference`, `conformance` <!-- evidence_categories: reference, conformance --> |

## Conformance evidence

GitHub Actions is disabled org-wide, so the hosted `gnn conformance (pinned)`
jobs recorded here do not run; a declared job or a green badge is not evidence.
The evidence is a local run on the exact commit against the repository's own
checkout:

```bash
python -m gnn.importers check --repo <repo> --expected-tag <tag> \
  --expected-commit <sha> --require-pointer
```

Add `--typecheck` when the row's `kind` is `spec`, and record the command and
its result in the adoption PR. Every active row's `conformance.local_arm` names
the local command that checks its declared specifications or its data contract.
The dependency and receipt rows in the companion table link to their own test commands. The organization's reusable
[`gnn-conformance.yml`](https://github.com/ActiveInferenceInstitute/.github/blob/main/.github/workflows/gnn-conformance.yml)
remains the documented path for when Actions returns.

## How to read this registry

- **Pinned GNN revision** names the GNN release tag and commit recorded in the
  repository's own pin file or dependency declaration, or in the contract named
  in the row. Pins can differ by repository. FEP_Formal records its separate
  pair by content hash. A pin is a declaration. The consumer gate owns
  the conformance result.
- **Conformance / validation evidence** names the workflow job, test file or
  documented command that a repository uses to check its GNN surface. Where no
  GNN-specific CI job exists, the row says so and cites the test file instead.
- **What it models** is taken from the repository's own description or README,
  not from a third party.

## Method and scope

The online check resolves each default branch to a commit, then reads the
declared pin, workflow and conformance pointer at that revision. For the
two content-hash entries it compares every declared SHA-256 digest with
the corresponding upstream source bytes. A match establishes the recorded
binding. Execution, branch rules and scientific results require their own
evidence. The linked pages date any narrower observations.

The first inventory in November 2026 searched for GNN documents, pin files
and conformance jobs. The 52 entries comprise 30 model or specification
rows, 14 pin-only rows and eight contract rows. A contract row records how
the repository consumes GNN in its own configuration.

Repositories that only mention GNN in passing are not listed, and
`Working_Groups` and `aii-org` carry no GNN artifact. The initialized
`Active_Inference_Un0` and `Bots` repositories have `docs/manuscript/` trees
and carry no registered GNN model or pin.

## Refresh contract

This registry is a dated snapshot of mechanisms, not a currency ledger: the
JSON observation date names the last full pass, and each row names the pin file (or
contract) that records what the repository declares and the job, test or
command that carries its evidence. Currency is owned by those artifacts, not by
this page: when a row and the repository disagree, the repository wins.

Rows are re-verified from origin with the read-only method above as part of
GNN release-tag preparation and on request; a closeout that moves a row's
subject re-verifies it, as the
[paired-revision procedure](../development/fep_lean_paired_revision.md) does
for the `fep_formal` row when it bumps the companion pin.

For JSON file pins, the specification count follows the reader’s inputs.
The online check compares a nonempty `spec_files` list with the registry.
If the field is absent or empty, the local reader discovers the inputs. For example, the language
model names nine models and keeps 16 mutation tests separate. The category
theory course names one learner model whose file ends in `.md`. A filename
search alone would return the wrong count for each.

The tables are maintained here and in
[importers.json](importers.json), one row per repository with its pin path,
revision, specification count and conformance job. `scripts/check_importer_registry.py`
keeps the two forms one artifact — same repositories, well-formed rows, each
row's pin resolving to the tag it names, the declared upstream release
resolving to its tag, and the spec-count contract per row kind — and runs
offline in `run.sh gates` and the `quality` job. That gate checks internal consistency only; it makes no claim about any
repository's current state. Currency stays report-only: the same script with
`--online` resolves each public repository's default branch once and reads its
pin, workflow and `.github/GNN.md` pointer from that commit. With `--json`,
`observations` records each checked repository's revision and whether the read
matched the registry, found drift or was unavailable. Rows recorded as private
are probed for their visibility flag only; a private row whose repository is
now public is reported as `origin-visibility-drift`. This report supports
release preparation and stays outside the blocking gate.

A consumer pinned to v6.0.0 can verify that exact revision with the shared
reader. Run the command in the consumer checkout.

```bash
python -m gnn.importers check --repo . --expected-tag v6.0.0 --expected-commit fe5f9cc0d717e71e3855e0029843da4cc98ef3d4
```

## Workflow groups

`importers.json` also carries a `workflow_groups` block: one entry per set of
repositories that share a concern, with the canonical implementation of that
concern and the step each member takes to use it. The `gnn-fep` group is the
[GNN–FEP contract](../workflows/gnn-fep.md): twenty-two members, one pin reader
(`src/gnn/importers.py`, called as `python -m gnn.importers check --repo .`).

Each member row records its role, how it reaches the reader (`direct`, or
`wrapper` with the file and the reason), its current arm, its pin path, its
`.github/GNN.md` pointer, its documentation hub and its manuscript producer.
`scripts/check_importer_registry.py` compares that block with the contract page's
member table in both directions and refuses a member that records a private pin
reader instead of the canonical command, so the contract and the data cannot
drift apart. It records the copies members still carry; it does not claim they
are already gone.

`Generalized_Notation_Notation` is the upstream member, not an importer to
migrate: it owns `src/gnn/importers.py` and has no GNN pin or pointer. Do not run
the importer command above on this checkout; its companion pins describe
dependencies, not a GNN revision it consumes. Follow the contract's
[upstream boundary](../workflows/gnn-fep.md#the-reader-is-not-for-this-repositorys-own-tree).
Verify the reader with `python -m pytest tests/gnn/test_importers.py` and the
group with `python scripts/check_importer_registry.py`. Retain `./run.sh gates`
as this repository's whole gate; its focused `lint`, `type` and `docs` arms
remain available.

## Pinned conformance baseline without a GNN specification

Fourteen repositories carry no `.gnn.md` specification but pin GNN and publish
the `gnn conformance (pinned)` context. Each carries `.github/gnn-pin.json` and
`.github/GNN.md`, plus a `gnn-conformance` job in the workflow named below
(re-read 2026-11-15). See [the JSON registry](importers.json) for each declared release. The job bodies share a baseline
shape: each reconstructs the pin, installs exactly that revision and runs the
repository's GNN sketch check, and `.github/GNN.md` records what it parses.
`Start` checks its registered clone revision and runs its orchestrator tests.
Its second conformance arm installs the pinned GNN revision and checks the
parser, syntax, and types of the upstream static perception exemplar. Start
pins `v5.4.1` at `1b21e17`. Its local adoption passed the Linux 3.11 and 3.12
test gates and both GNN arms. [Pin file](https://github.com/ActiveInferenceInstitute/Start/blob/884971b74f83964777c11ff4e93e5e421533727b/.github/gnn-pin.json) [Conformance guide](https://github.com/ActiveInferenceInstitute/Start/blob/884971b74f83964777c11ff4e93e5e421533727b/docs/development/gnn_conformance.md) [Start #61](https://github.com/ActiveInferenceInstitute/Start/pull/61)

| Repository | Workflow carrying the job | Evidence categories |
| --- | --- | --- |
| [AEOS](https://github.com/ActiveInferenceInstitute/AEOS) | [`.github/workflows/aeos.yml`](https://github.com/ActiveInferenceInstitute/AEOS/blob/1ab534980f98806c9490fc64b22aded8d06951f4/.github/workflows/aeos.yml). The earlier [v5.4.1 pin](https://github.com/ActiveInferenceInstitute/AEOS/blob/1ab534980f98806c9490fc64b22aded8d06951f4/.github/gnn-pin.json) and [conformance pointer](https://github.com/ActiveInferenceInstitute/AEOS/blob/1ab534980f98806c9490fc64b22aded8d06951f4/.github/GNN.md) were qualified in [PR #24](https://github.com/ActiveInferenceInstitute/AEOS/pull/24). The current [pin](https://github.com/ActiveInferenceInstitute/AEOS/blob/e1bf39a503a03ce357cdf0facc2f5eb2173a438f/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([AEOS #25](https://github.com/ActiveInferenceInstitute/AEOS/pull/25)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [ATLAS](https://github.com/ActiveInferenceInstitute/ATLAS) | `.github/workflows/gate.yml` at [a0abb07](https://github.com/ActiveInferenceInstitute/ATLAS/blob/a0abb07826d7d694a16d3ee87f4a93b65db1fa11/.github/workflows/gate.yml) | `reference`, `source_pin`, `conformance`, `installed_import`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, installed_import, cli_invocation --> |
| [ActiveInferenceJournal](https://github.com/ActiveInferenceInstitute/ActiveInferenceJournal) | `.github/workflows/gnn-conformance.yml` at [6bb7a85](https://github.com/ActiveInferenceInstitute/ActiveInferenceJournal/blob/6bb7a859de4c867884d27783bc1e0d41837e7bed/.github/workflows/gnn-conformance.yml). The current [pin](https://github.com/ActiveInferenceInstitute/ActiveInferenceJournal/blob/f073d4b24aab2b7b956bd5f08a0c7f93e1ef9d0d/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([ActiveInferenceJournal #77](https://github.com/ActiveInferenceInstitute/ActiveInferenceJournal/pull/77)). | `reference`, `source_pin`, `conformance`, `cli_invocation`, `installed_import` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation, installed_import --> |
| [Garden-of-Iris](https://github.com/ActiveInferenceInstitute/Garden-of-Iris) | [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/Garden-of-Iris/blob/994b834f8ebafa7c75eb79d93e6d51f0d7abbeb8/.github/workflows/ci.yml). The earlier [v5.4.1 pin](https://github.com/ActiveInferenceInstitute/Garden-of-Iris/blob/994b834f8ebafa7c75eb79d93e6d51f0d7abbeb8/.github/gnn-pin.json) and [conformance pointer](https://github.com/ActiveInferenceInstitute/Garden-of-Iris/blob/994b834f8ebafa7c75eb79d93e6d51f0d7abbeb8/.github/GNN.md) were qualified in [PR #33](https://github.com/ActiveInferenceInstitute/Garden-of-Iris/pull/33). The current [pin](https://github.com/ActiveInferenceInstitute/Garden-of-Iris/blob/adb7296f72d1ce97345db392804b4b7606da0233/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([Garden-of-Iris #37](https://github.com/ActiveInferenceInstitute/Garden-of-Iris/pull/37)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [ISSS](https://github.com/ActiveInferenceInstitute/ISSS) | Archived. Historical workflow `.github/workflows/ci.yml` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Journal_Utilities](https://github.com/ActiveInferenceInstitute/Journal_Utilities) | `.github/workflows/test.yml`. The current [pin](https://github.com/ActiveInferenceInstitute/Journal_Utilities/blob/d24dac16910e10939fd116b1aaaf517602c39727/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([Journal_Utilities #79](https://github.com/ActiveInferenceInstitute/Journal_Utilities/pull/79)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Knowledge-Engineering](https://github.com/ActiveInferenceInstitute/Knowledge-Engineering) | [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/Knowledge-Engineering/blob/580ea9b1459240f5fbfb6868b3d44a1bacc36084/.github/workflows/ci.yml). The current [pin](https://github.com/ActiveInferenceInstitute/Knowledge-Engineering/blob/0cca3b47ced22f499c6b9b27a497267788ad5f76/.github/gnn-pin.json) records `v6.0.0` at `574a43e`. Both source and installed Full gate modes passed the released exemplar and Publishing checks. [Adoption PR #28](https://github.com/ActiveInferenceInstitute/Knowledge-Engineering/pull/28) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [NoOrg](https://github.com/ActiveInferenceInstitute/NoOrg) | `.github/workflows/ci.yml`. The current [pin](https://github.com/ActiveInferenceInstitute/NoOrg/blob/e4a96e907f9a99d589785325bcfc7933a6e7fd35/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([NoOrg #47](https://github.com/ActiveInferenceInstitute/NoOrg/pull/47)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Parr_et_al_2022_ActInf_Textbook](https://github.com/ActiveInferenceInstitute/Parr_et_al_2022_ActInf_Textbook) | `.github/workflows/ci.yml`. The current [pin](https://github.com/ActiveInferenceInstitute/Parr_et_al_2022_ActInf_Textbook/blob/57be2a1927db24f59f3122ebaa2891272efab480/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([Parr_et_al_2022_ActInf_Textbook #27](https://github.com/ActiveInferenceInstitute/Parr_et_al_2022_ActInf_Textbook/pull/27)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Research-Discovery-Engine](https://github.com/ActiveInferenceInstitute/Research-Discovery-Engine) | Archived. Historical workflow `.github/workflows/ci.yml` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Start](https://github.com/ActiveInferenceInstitute/Start) | `.github/workflows/ci.yml` at [`884971b`](https://github.com/ActiveInferenceInstitute/Start/blob/884971b74f83964777c11ff4e93e5e421533727b/.github/workflows/ci.yml). The current [pin](https://github.com/ActiveInferenceInstitute/Start/blob/8285c6bf241a811edb0fd58d97c6551b1bb504a0/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([Start #65](https://github.com/ActiveInferenceInstitute/Start/pull/65)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Symposium](https://github.com/ActiveInferenceInstitute/Symposium) | `.github/workflows/ci.yml` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [gen25](https://github.com/ActiveInferenceInstitute/gen25) | Archived. Historical workflow `.github/workflows/docs.yml` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [institute_website](https://github.com/ActiveInferenceInstitute/institute_website) | [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/institute_website/blob/f536a6fdcdcd0b6ca21e7c8bb09a7363a8ca5aaf/.github/workflows/ci.yml). The earlier [v5.4.1 pin](https://github.com/ActiveInferenceInstitute/institute_website/blob/f536a6fdcdcd0b6ca21e7c8bb09a7363a8ca5aaf/.github/gnn-pin.json) and [conformance guide](https://github.com/ActiveInferenceInstitute/institute_website/blob/f536a6fdcdcd0b6ca21e7c8bb09a7363a8ca5aaf/.github/GNN.md) record the upstream static perception exemplar. The local GNN conformance, site build and full gates passed for [PR #56](https://github.com/ActiveInferenceInstitute/institute_website/pull/56). The current [pin](https://github.com/ActiveInferenceInstitute/institute_website/blob/047a729b4a7d35b98373883465f6ae77b35b1667/.github/gnn-pin.json) records `v6.0.0` at `574a43e` ([institute_website #57](https://github.com/ActiveInferenceInstitute/institute_website/pull/57)). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |

## Revisions recorded in the repository's own contract

These repositories carry GNN files or GNN bridge code on the default branch and
record the upstream revision in their own contract. Five carry a
`.github/gnn-pin.json`. Courses and Active Inference Ontology publish dedicated
conformance jobs. ActiveInferenceCategoryTheory and act_inf_metaanalysis run
conformance inside a combined job. The `pymdp` repository runs the reader from
its local `./gate.sh gnn` arm. Step By Step records its revision in `pyproject.toml`
and checks its authored `models/*.md` through its local gate. Earlier release
observations retain their historical scope.

| Repository | GNN content | Where the revision is recorded | Evidence categories |
| --- | --- | --- | --- |
| [ActiveInferenceCategoryTheory](active-inference-category-theory.md) | `gnn/learner_perception_model.md`, `gnn/map_the_model.template.md` | Current pin `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/bef6a8e085ca3156f59a325aef1663bfa85c5fc2/.github/gnn-pin.json). Earlier observation: Verification run in [`gnn/README.md`](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/main/gnn/README.md) at commit `75c834bd` (v5.1.0); it also carries `.github/gnn-pin.json` (`v5.1.0`). The `gnn conformance (pinned)` step runs inside the `gate` job. [Workflow at 8d92412](https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/blob/305130700b3fa027e343b84def943dfaf4b0f2ea/.github/workflows/docs.yml) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [act_inf_metaanalysis](act-inf-metaanalysis.md) | `gnn/h1_fep_universality.md`, `gnn/h4_predictive_coding.md`, `gnn/h8_language_aif.md` | Current pin `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/act_inf_metaanalysis/blob/f4d2cda21a3cb92864c3577d9d11a68643df7403/.github/gnn-pin.json). Earlier observation: [`gnn/README.md`](https://github.com/ActiveInferenceInstitute/act_inf_metaanalysis/blob/main/gnn/README.md): revision `v5.1.0`/`75c834bd`, an archive extract recipe, and recorded model SHA-256 digests; it also carries `.github/gnn-pin.json` (`v5.1.0`). The `Pinned GNN conformance` step runs inside the `gate` job. [Workflow at 4f00863](https://github.com/ActiveInferenceInstitute/act_inf_metaanalysis/blob/4f00863556ed38d322b8eddb393cea20e8e09825/.github/workflows/ci.yml) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [courses](courses.md) | `course_development/gnn/01_gnn_syntax/` (syntax module, lab, model exemplars) | Current pin `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/courses/blob/b4ebf21fc08259b521a13b6646a915941d70a704/.github/gnn-pin.json). Earlier observation: [`course_development/gnn/01_gnn_syntax/models/README.md`](https://github.com/ActiveInferenceInstitute/courses/blob/main/course_development/gnn/01_gnn_syntax/models/README.md) provenance table (release `v5.1.0`, commit `75c834bd`; the exemplars are byte-identical at `v5.0.3`) with a `git show` and `diff` recipe against the pinned corpus; it also carries `.github/gnn-pin.json` (`v5.1.0`) and a `gnn conformance (pinned)` job (2026-11-11) | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [pymdp](pymdp.md) | Bridge code `pymdp/gnn.py`, `examples/gnn/publish_gnn_spec.py`, `test/test_gnn_bridge.py`, `docs-mkdocs/guides/gnn-interoperability.md` | Current pin `v6.0.0` · `fe5f9cc0` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/pymdp/blob/0d701e6a3aa5223f558e9f33d7fb325d1e06ef20/.github/gnn-pin.json). Earlier observation: `.github/gnn-pin.json` (`v5.1.0` · `75c834bd`) and `.github/GNN.md`, which names the local `./gate.sh gnn` arm; `GNN_PINNED_RELEASE` and `GNN_PINNED_REVISION` in [`pymdp/gnn.py`](https://github.com/ActiveInferenceInstitute/pymdp/blob/master/pymdp/gnn.py) mirror the pin; the scaling-manifest verifier landed in PR #12 (default branch `master`) | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |
| [Active_Inference_Ontology](active-inference-ontology.md) | Term export `GNN/act_inf_ontology_terms.json`, `GNN/README.md` | Current pin `v6.0.0` · `574a43ed` in [`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/127a5c26b92026d6b7b661721ae0f752d051f7c9/.github/gnn-pin.json). Earlier observation: [`GNN/declared-labels.json`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/main/GNN/declared-labels.json) records the audited GNN source at `v5.1.0` / `75c834bd` with its SHA-256. GNN separately pins the ontology repository at `ad808b12d51ec990227d52c528f62db36dfd54bc` (15 of 64 declared labels resolved) in `src/gnn/ontology/ontology-pin.json`; the repository also carries `.github/gnn-pin.json` (`v5.1.0`) and a `gnn conformance (pinned)` job (re-read 2026-11-12). | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |
| [Step_By_Step_Active_Inference](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/e375edb313421b544d6d980e0d9c5b7818b95cdc/docs/development/local-ci.md) | [17 tutorial models](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/tree/e375edb313421b544d6d980e0d9c5b7818b95cdc/models), including perception, policy precision, and group simulation | `v6.0.0` · `fe5f9cc0` in [`pyproject.toml`](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/e6f1b111fcf4f6b039166d514ce08aa4de621079/pyproject.toml). The [local gate](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/e375edb313421b544d6d980e0d9c5b7818b95cdc/scripts/local_ci.sh#L91-L95) runs `gnn validate --strict` on each `models/*.md`. | `reference`, `source_pin`, `conformance`, `cli_invocation` <!-- evidence_categories: reference, source_pin, conformance, cli_invocation --> |
| [FEP_Evolution](fep-evolution.md) | Authored GNN models under `models/`, with integration notes in [`docs/reproduction/gnn-current-integration.md`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/d17fa377da6127a43fcd21a81638bbfe37209493/docs/reproduction/gnn-current-integration.md) | Current pin `v6.0.0` · `fe5f9cc0` in [`config/upstream_sources.json`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/8e151cdbc8831e9ca981976370824c9a4310ea50/config/upstream_sources.json), entry `gnn`, with per-file SHA-256 owner hashes | [`.github/GNN.md`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/d17fa377da6127a43fcd21a81638bbfe37209493/.github/GNN.md); CI job `numerical` in [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/d17fa377da6127a43fcd21a81638bbfe37209493/.github/workflows/ci.yml); local `GNN_ROOT=<gnn-checkout> PYTHONPATH=src MPLBACKEND=Agg uv run --frozen --no-sync python -m scripts.verify numerical` | `reference`, `source_pin`, `conformance` <!-- evidence_categories: reference, source_pin, conformance --> |

## Upgrade holds

No upgrade holds remain for v5.4.0.

Journal_Utilities adopted v5.4.0 in
[Journal_Utilities #72](https://github.com/ActiveInferenceInstitute/Journal_Utilities/pull/72).
Its three live YouTube enumeration checks passed on 2026-12-01 in an environment
that allows `www.youtube.com`, together with its full gate at `196016c`
([Journal_Utilities #69](https://github.com/ActiveInferenceInstitute/Journal_Utilities/issues/69#issuecomment-7300728866)).
Active_Inference_Ontology adopted v5.4.0 with a manuscript re-render in
[Ontology #30](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/pull/30),
COGANT after full package and metrics qualification in
[COGANT #38](https://github.com/ActiveInferenceInstitute/COGANT/pull/38), and
active_inference_battleship in
[Battleship #34](https://github.com/ActiveInferenceInstitute/active_inference_battleship/pull/34)
with its publication evidence renewed in
[Battleship #35](https://github.com/ActiveInferenceInstitute/active_inference_battleship/pull/35).

GitHub confirmed on 2026-12-02 that Research-Discovery-Engine, GEN24, gen25,
and ISSS are archived and publicly readable. Their links below document the
original archive requests.
[Research-Discovery-Engine #101](https://github.com/ActiveInferenceInstitute/Research-Discovery-Engine/issues/101),
[GEN24 #24](https://github.com/ActiveInferenceInstitute/GEN24/issues/24),
[gen25 #16](https://github.com/ActiveInferenceInstitute/gen25/issues/16),
[ISSS #27](https://github.com/ActiveInferenceInstitute/ISSS/issues/27).

## Exclusions

- `Active_Fedference` was excluded on 2026-11-02 because its `main` branch had
  no GNN content then. The [current evidence](active-fedference.md) records
  its standard sentinel model, separate extension documents and importer job.

## Related

- [GNN documentation hub](../README.md)
- [Flat documentation index](../INDEX.md)
- [GEO_INFER interchange notes](../other/geo_infer/README.md)
- [FEP_Formal bridge notes](../other/fep_lean/README.md)

## Evidence categories

Each row declares `evidence_categories` in the JSON and in the adjacent prose
marker. The strict gate checks both directions, including duplicates and unknown
categories. These categories identify evidence surfaces; they do not certify a
successful run or imply that a source pin is an installed package import.

- `installed_import`: a consumer checks an installed GNN Python distribution.
- `source_pin`: a file declares the upstream source revision or content custody.
- `cli_invocation`: a consumer invokes the GNN command or shared reader explicitly.
- `paired_interchange`: a consumer validates the paired GNN interchange contract.
- `conformance`: the row names a conformance workflow or local gate.
- `reference`: the row provides a documentation or contract reference.

Online observations record `matched`, `drift`, or `unavailable`, with a reason
for unavailable authentication, permission, HTTP, or transport observations.
Incomplete observations do not report partial findings as confirmed drift.

The online command exits 2 for incomplete observations, 1 for confirmed failures,
and 0 when checks pass. JSON `status` distinguishes these outcomes explicitly.
