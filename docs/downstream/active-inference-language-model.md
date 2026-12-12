# active_inference_language_model

**Repository**: [`ActiveInferenceInstitute/active_inference_language_model`](https://github.com/ActiveInferenceInstitute/active_inference_language_model)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A fully explicit discrete language stack in pymdp, from letters through document
position, with a gate-audit method that binds every reported number to a recorded
run. GNN is the notation for the model ladder.

## GNN specification

- `gnn/models/L1_letter.gnn.md` through `gnn/models/L6_narrative.gnn.md`
  (L1, L1g, L2a, L2b, L3, L4, L5, L5w, L6), with mutation variants under
  `gnn/mutations/`.
- `gnn/SPEC.md` states the AILM-side subset of GNN that `src/ailm/gnn/` reads and
  enforces, and what it deliberately does not check.
- `gnn/README.md` and `gnn/AGENTS.md` route the model ladder.

At [`4362573b`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/.github/GNN.md),
the pin selects nine model files. The 16 deliberately altered inputs in
`gnn/mutations/` belong to a separate test suite. On 2026-12-12 the
v6.0.0 reader type-checked the nine selected models and validated the
pointer. The registry counts the selected inputs.

## Pinned GNN revision

Origin `main` at [`78c88086`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/78c880867e20b538e0fedfa2394d434a8a6242a9/gnn/upstream.json)
declares `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041` (observed 2026-12-06).

Earlier observation.

The [AILM pin at `6ec3ac7b`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/6ec3ac7bc15a56f05506e28630bbebc9610df696/gnn/upstream.json)
declares `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91` (December 2, 2026).
The locked local GNN profile verified the released source, checked all 25
specifications, and passed 276 conformance tests with no skips. The locked
documentation profile also passed.
[AILM #54](https://github.com/ActiveInferenceInstitute/active_inference_language_model/pull/54)

Earlier v5.4.0 observation.

Origin `main` at [`aeb9a19c`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/aeb9a19c47ab13aef4f4b88b27480a1d91aaa122/gnn/upstream.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `gnn/upstream.json`
(observed 2026-11-30).
[active_inference_language_model #53](https://github.com/ActiveInferenceInstitute/active_inference_language_model/pull/53) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`dc8fbee4`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/dc8fbee4b4058f69159048476906975554fd3bc5/gnn/upstream.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`5044ef97`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/5044ef9730d00da03d23babdc09a3e8f8ff256da/gnn/upstream.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`596adb60`](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/596adb6035b278112f9145c6797cf794dfc320ae/gnn/upstream.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `gnn/upstream.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`gnn/upstream.json` pins the upstream repository at tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- CI job key `gnn-interop` in `.github/workflows/ci.yml`, display name
  `gnn conformance (pinned)`, materializes the pinned GNN release at
  `refs/gnn-upstream/checkout`, asserts its HEAD equals the pin, and runs
  `scripts/verify_gnn_release.py` with `AILM_REQUIRE_GNN_INTEROP=1`, so a missing
  prerequisite fails instead of skipping.
- `src/ailm/gnn/conformance.py` enforces the AILM-side parse contract against a
  live pymdp agent.

## Verification limits

[AILM #43](https://github.com/ActiveInferenceInstitute/active_inference_language_model/pull/43)
records the local v5.3.0 adoption gate, with 276 passing native tests and 25
specifications accepted by the released reader. The v1.0.0 scientific edition
retains its original custody. The corrective GUM rerun and a new edition have
their own publication gate. [AILM #41](https://github.com/ActiveInferenceInstitute/active_inference_language_model/issues/41)
