# on_policy_distillation

**Repository**: [`ActiveInferenceInstitute/on_policy_distillation`](https://github.com/ActiveInferenceInstitute/on_policy_distillation)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

On-policy distillation formalized as active inference in finite variational
models: reverse-KL free energy, student-induced sampling, a two-agent pymdp
classroom, and machine-checked reproducible manuscript artifacts. Three GNN
specifications carry the small models the argument depends on.

## GNN specification

- `gnn/bernoulli_toy.gnn.md` — the Bernoulli toy model.
- `gnn/graph_world.gnn.md` — the graph-world environment.
- `gnn/si_tmaze.gnn.md` — the student-induced T-maze.

## Pinned GNN revision

Origin `main` at [`256acf09`](https://github.com/ActiveInferenceInstitute/on_policy_distillation/blob/256acf097ab949e41c571edaa3ee1911f9750304/gnn/upstream.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `gnn/upstream.json`
(observed 2026-11-30).
[on_policy_distillation #40](https://github.com/ActiveInferenceInstitute/on_policy_distillation/pull/40) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`23ced63b`](https://github.com/ActiveInferenceInstitute/on_policy_distillation/blob/23ced63bf8c43e360d8db1c325e6fc1840dcfb5f/gnn/upstream.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`0c3cb457`](https://github.com/ActiveInferenceInstitute/on_policy_distillation/blob/0c3cb45749adba2d7824b00c62bc83e8ae5a1f05/gnn/upstream.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`e3506797`](https://github.com/ActiveInferenceInstitute/on_policy_distillation/blob/e3506797fe9f1656b68e541954c0e5209dee6d25/gnn/upstream.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `gnn/upstream.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`gnn/upstream.json` records tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, package version `5.1.0`,
`date_recorded` 2026-11-12, and the pinned parser entry point
`gnn.parsers.markdown_parser.MarkdownGNNParser`.

## Conformance and validation evidence

- `tests/test_gnn.py` validates the specifications with the pinned parser;
  `tests/test_gnn_upstream_conformance.py` checks the recorded upstream revision.
- A local `src/gnn` package (parser, upstream, concordance and model modules)
  carries the bridge code the tests exercise.
- `.github/workflows/ci.yml` job key `release-gate` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it provisions the revision
  pinned in `gnn/upstream.json` and runs the conformance check as a named job
  instead of a hidden step; both GNN test modules remain part of the suite.

## Verification limits

The installed v5.3.0 reader validated all three specifications. The
local gate passed 25 interoperability and 12 documentation tests. [on_policy_distillation #35](https://github.com/ActiveInferenceInstitute/on_policy_distillation/pull/35)
