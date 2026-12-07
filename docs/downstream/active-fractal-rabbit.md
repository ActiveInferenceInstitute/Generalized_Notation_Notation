# active_fractal_rabbit

**Repository**: [`ActiveInferenceInstitute/active_fractal_rabbit`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit)
· **Default branch**: `main` · **Verified**: pin, pointer and workflow read on 2026-11-15 at [5ae8174](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/tree/5ae81747573f3291bde8c02d7cccc323606c0128).

## What it models

A closed-loop research scaffold for active-inference analysis of synthetic
sporadic waypoint data. The external simulator boundary stays explicit:
FractalRabbit is pinned to its own commit, fetched and built into `.cache/`, and
not committed here; the inference layer runs a real pinned pymdp JAX agent
alongside a transparent reference filter. The pin file declares the claim
boundary `synthetic-only`.

## GNN specification

- `models/single_factor_reference.gnn.md`
- `models/factorial_latent_mode.gnn.md`

Both are listed in the pin file's `spec_files`.

## Pinned GNN revision

Origin `main` at [`df7d9d9d`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/df7d9d9da1f38e4d937c0b881f2a1297314c1684/.github/gnn-pin.json)
declares `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041` (observed 2026-12-06).

Earlier observation.

Origin `main` at [`d9803066`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/d9803066bb25aefca83251664891560556285eb5/.github/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `.github/gnn-pin.json`
(observed 2026-11-30).
[active_fractal_rabbit #44](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/pull/44) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`1d4a3631`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/1d4a3631a992e93122ea9f156884a4e54a9d7a50/.github/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`7ce60976`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/7ce60976da0dd6f78cce66a7fffc808e8019f3c1/.github/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`f8c030b8`](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/f8c030b8b2237591d744f65a481c5e6d6db70c2d/.github/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `.github/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`.github/gnn-pin.json` (schema `gnn-importer-pin/v1`) records tag
`v5.1.0`, revision `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, version 5.1.0,
`pinned_on` 2026-11-12, and the claim boundary `synthetic-only`.

## Conformance and validation evidence

- `.github/workflows/ci.yml` job key `gnn-conformance` invokes `./run.sh gnn`.
  The arm validates the pin, pointer and the two specifications with
  `python -m gnn.importers check`, then requires a nonempty, zero-skip run of
  `tests/test_gnn_spec.py` against the pinned parser. The project documents
  the separately published `gnn conformance (local)` status as required on `main`.
- `src/active_fractal_rabbit/gnn_spec.py` implements the spec surface.

## Verification limits

The source declares both checks. Current CI results and branch protection
require separate verification.
