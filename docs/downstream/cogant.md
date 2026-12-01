# COGANT

**Repository**: [`ActiveInferenceInstitute/COGANT`](https://github.com/ActiveInferenceInstitute/COGANT)
· **Default branch**: `main` · **Verified**: pin, lock, pointer and workflow read on 2026-11-15 at [5a3833e](https://github.com/ActiveInferenceInstitute/COGANT/tree/5a3833e08d916c9a5040f754fdf4de4f4c444331).

## What it models

COGANT deterministically translates Python, JavaScript and TypeScript codebases
into active inference GNN state-space models, with a reverse synthesizer that
reconstructs runnable code from a GNN bundle. GNN is both the output format and
the validation target.

## GNN specification

- Format documentation: `cogant/docs/theory/gnn_format.md`,
  `cogant/docs/theory/gnn_format_reference.md`, and the concept page
  `cogant/docs/concepts/gnn.md`.
- Emitted models: `cogant/examples/zoo/04_pomdp_minimal/model.gnn.md`,
  `06_hierarchical/model.gnn.md`, `12_full_pomdp/model.gnn.md`.
- Bridge implementation: `cogant/py/cogant/gnn/upstream_bridge/`.

## Pinned GNN revision

Origin `main` at [`1eafbff2`](https://github.com/ActiveInferenceInstitute/COGANT/blob/1eafbff2a96cc170a0cfa639f9596bd5d6e261f5/.github/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `.github/gnn-pin.json`
(observed 2026-12-01).
[COGANT #38](https://github.com/ActiveInferenceInstitute/COGANT/pull/38) records the adoption and its local conformance run.

Earlier v5.2.1 observation.

Origin `main` at [`3ac0c823`](https://github.com/ActiveInferenceInstitute/COGANT/blob/3ac0c82328cec9d99283d02e834ed1c40ca6cb07/.github/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`3746482e`](https://github.com/ActiveInferenceInstitute/COGANT/blob/3746482e68a506485044222a39fc8cb5a5f6c36a/.github/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `.github/gnn-pin.json`
(observed 2026-11-28).

The optional `upstream` dependency in `cogant/pyproject.toml` and the resolved
GNN package in `cogant/uv.lock` name the same v5.2.0 commit. The historical compatibility receipt
`cogant/docs/evaluation/gnn_v5_0_3_compatibility.json` records its 20 passing
upstream steps against `v5.0.3` at `8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`.

## Conformance and validation evidence

- `.github/workflows/ci.yml` job key `gnn-conformance` runs the `gnn` arm of
  `run_gate.py`. The arm uses the shared `gnn.importers` reader, then runs the
  `cogant/scripts/gnn_conformance_probe.py` model check and selected upstream
  Steps 3, 5 and 6. The probe binds the installed parser to the pinned
  commit through its PEP 610 distribution metadata. The workflow also
  runs `cogant/tests/unit/test_gnn_upstream_bridge.py` and the bridge contract tests.
- `cogant/docs/cookbook/14_gnn_validation.md` is the validation walkthrough;
  `cogant/docs/evaluation/GNN_VALIDATION_REPORT.md` and
  `cogant/docs/evaluation/GNN_UPSTREAM_AUDIT_SURFACE.md` carry recorded results.

## Verification limits

The source read verifies the declarations and the check definition. Current
CI results and reproduction of the historical 5.0.3 receipt require separate
evidence.
