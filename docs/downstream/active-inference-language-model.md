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

## Pinned GNN revision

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

Not verified: that the current `main` run of `gnn-interop` is green, and that the
pin is the latest available GNN release. The pin file and workflow definition
were read at `main` on 2026-11-02, and the job key and display name re-read on
2026-11-06.
