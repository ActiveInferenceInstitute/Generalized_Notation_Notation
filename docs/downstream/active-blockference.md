# ActiveBlockference

**Repository**: [`ActiveInferenceInstitute/ActiveBlockference`](https://github.com/ActiveInferenceInstitute/ActiveBlockference)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A CPU-oriented active inference library for deterministic, discrete-state
radCAD and cadCAD grid simulations: strict YAML/TOML configuration, canonical
`(y, x)` dynamics, persisted diagnostics, rendered artefacts and fail-closed
validation.

## GNN specification

- `specs/gridworld_3x3.gnn.md` — the committed 3×3 gridworld model.
- `docs/gnn.md` documents the GNN surface.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/8bdac0318dbef9ebde3a70c436c036cd23076042/specs/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

Origin `main` at [`20b1bdb8`](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/20b1bdb8d8754c35ba615d2b9406ac9486cfb185/specs/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `specs/gnn-pin.json`
(observed 2026-11-30).
[ActiveBlockference #46](https://github.com/ActiveInferenceInstitute/ActiveBlockference/pull/46) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`806b7002`](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/806b7002aae7f91f9ac399e5e01e03ea3ff1e902/specs/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`a4753c94`](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/a4753c94a165b30ef25b2b6216049df1b7f16bfa/specs/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`5aa31c0d`](https://github.com/ActiveInferenceInstitute/ActiveBlockference/blob/5aa31c0d5af0033947ed1b949773b41e62834f5b/specs/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `specs/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`specs/gnn-pin.json` records tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, `language_version` "GNN v1.1",
`recorded` 2026-11-12, and SHA-256 digests of five pinned parser files.

## Conformance and validation evidence

- `.github/workflows/ci.yml` job `gnn-conformance` validates the committed GNN
  specification with the parser pinned in `specs/gnn-pin.json`, installed into a
  separate runtime.
- `scripts/validate_gnn_spec.py`, `scripts/gnn_parser_probe.py`,
  `scripts/export_gnn_spec.py`, `tests/test_gnn_spec.py`, and
  `blockference/gnn.py`.

## Verification limits

Not verified: that the current `main` run is green. The pin file and workflow
definition were read at `main` on 2026-11-02.
