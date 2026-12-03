# ants

**Repository**: [`ActiveInferenceInstitute/ants`](https://github.com/ActiveInferenceInstitute/ants)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

An MDP-based active inference simulation of ant-colony foraging in a T-maze,
the code for *Active Inferants* (Friedman, Tschantz, Ramstead, Friston and
Constant, 2021, Frontiers in Behavioral Neuroscience). The GNN specification
restates the foraging generative model in the shared notation.

## GNN specification

- `gnn/ant_colony_foraging.gnn.md` — the declared foraging model.

## Pinned GNN revision

Origin `main` at [`93a27172`](https://github.com/ActiveInferenceInstitute/ants/blob/93a27172db7fa105f7f978444d934c496b6b1600/gnn/upstream.json) declares `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`.
The authored gate passed the model extraction and all seven dedicated conformance cases. [Adoption PR #26](https://github.com/ActiveInferenceInstitute/ants/pull/26)

Earlier v5.4.0 observation.

Origin `main` at [`46353262`](https://github.com/ActiveInferenceInstitute/ants/blob/46353262b16d3af24d1cd08e15836ce9e8439d58/gnn/upstream.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `gnn/upstream.json`
(observed 2026-11-30).
[ants #25](https://github.com/ActiveInferenceInstitute/ants/pull/25) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`81b041d3`](https://github.com/ActiveInferenceInstitute/ants/blob/81b041d3485c2dcc4aa63e2c8072621d6110b1b8/gnn/upstream.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`92fb6370`](https://github.com/ActiveInferenceInstitute/ants/blob/92fb6370e1a587d861b6f025d0556d746d05b57d/gnn/upstream.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`5afe1ade`](https://github.com/ActiveInferenceInstitute/ants/blob/5afe1adebe08cd4d5b28e8c42a0992029ba071a4/gnn/upstream.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `gnn/upstream.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`gnn/upstream.json` records tag `v5.1.0` and commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- `tests/test_gnn_conformance.py` checks the declaration against the pinned
  release; `gnn_conformance.py` and `scripts/validate_gnn_spec.py` implement it.
- `.github/workflows/ci.yml` job key `gnn-conformance` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it validates
  `gnn/ant_colony_foraging.gnn.md` with the parser revision pinned in
  `gnn/upstream.json`, and `tests/test_gnn_conformance.py` fails rather than
  skips when the pin is unavailable. The "Test (pytest + coverage)" step
  remains the general suite.

## Verification limits

The local v5.3.0 gate validated the committed model with the released
reader and passed the native ant-colony contract and documentation checks. [ants #23](https://github.com/ActiveInferenceInstitute/ants/pull/23)
