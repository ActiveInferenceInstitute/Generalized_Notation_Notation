# Biofirm

**Repository**: [`ActiveInferenceInstitute/Biofirm`](https://github.com/ActiveInferenceInstitute/Biofirm)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

An installable Python package for reproducible ecological control, bioregion
research and auditable decision analysis, with a pymdp active-inference
controller for simulating and comparing ecosystem trajectories. The pin file
declares the claim boundary `illustrative-ecological-control`.

## GNN specification

- `models/biofirm_ecosystem_variable.gnn.md` — listed in the pin file's
  `spec_files`.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/Biofirm/blob/59a9613c6a437288048a6e89b0247709a0946434/.github/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

Origin `main` at [`3bb0ed14`](https://github.com/ActiveInferenceInstitute/Biofirm/blob/3bb0ed142971eaa34f74ffdd9ad8be1dfc6c9e21/.github/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `.github/gnn-pin.json`
(observed 2026-11-30).
[Biofirm #60](https://github.com/ActiveInferenceInstitute/Biofirm/pull/60) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`2d914af3`](https://github.com/ActiveInferenceInstitute/Biofirm/blob/2d914af3862de659e8772471678c1423af4fecf4/.github/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`c09170c7`](https://github.com/ActiveInferenceInstitute/Biofirm/blob/c09170c7fa3e094fce213987f07cb124d3bdee47/.github/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`31177576`](https://github.com/ActiveInferenceInstitute/Biofirm/blob/31177576728e6e258019b2650c33fcd54e71e70f/.github/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `.github/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`.github/gnn-pin.json` (schema `gnn-importer-pin/v1`) records tag `v5.1.0`,
revision `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, version 5.1.0,
`recorded` 2026-11-12, the spec directory and file, and the claim boundary.

## Conformance and validation evidence

- `tests/test_gnn.py` exercises the spec surface; `src/biofirm/gnn.py`
  implements it.
- `.github/workflows/ci.yml` job key `gnn-conformance` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it validates
  `models/biofirm_ecosystem_variable.gnn.md` with the parser revision pinned in
  `.github/gnn-pin.json`, and `tests/test_gnn.py` fails rather than skips when
  the explicitly selected pin is unavailable.

## Verification limits

Not verified that the current `main` run of `gnn-conformance` is green.
