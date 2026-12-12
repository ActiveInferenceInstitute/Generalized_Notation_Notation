# Active_Chessference

**Repository**: [`ActiveInferenceInstitute/Active_Chessference`](https://github.com/ActiveInferenceInstitute/Active_Chessference)
· **Default branch**: `main` · **Verified**: 2026-12-12 at `4f5c49f1`.

## What it models

Chess and chess variants (for example hexapawn) as generative models for active
inference agents, with a preprint, *Chess as Generative Models*.

## GNN specification

[`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/4f5c49f10123a648b56a6bef056ad508d7e37732/.github/gnn-pin.json)
lists all 14 committed specifications in `spec_files`, for example
`src/gnn_chess/models/hexapawn_m0_white.gnn.md`.

## Pinned GNN revision

The pin (schema `gnn-importer-pin/v1`) records tag `v6.0.0`, commit
`574a43ed25670d52e1e6c0a8418ab25cb2f47041`, `recorded` 2026-12-09, and the
SHA-256 of seven upstream parser files. The installed runtime is the upstream
wheel pinned by URL and SHA-256 in `pyproject.toml`.

## Conformance and validation evidence

- [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/4f5c49f10123a648b56a6bef056ad508d7e37732/.github/workflows/ci.yml)
  job `gnn-conformance` (`gnn conformance (pinned)`) runs `./run.sh gnn`; the
  arms are defined once in `scripts/gate.py`.
- [`.github/GNN.md`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/4f5c49f10123a648b56a6bef056ad508d7e37732/.github/GNN.md)
  names the pin, the revision and the job.

## Local verification

[Active_Chessference #8](https://github.com/ActiveInferenceInstitute/Active_Chessference/pull/8)
moved the parser to GNN 6.0.0. At the revision above, `./run.sh all`
passed locally on macOS arm64. The shared reader accepted all 14
specifications with `--typecheck`, the generator reported current models
and the independent package validator accepted each model. The earlier
symbolic-dimension failures apply to the preceding model set only.

The fast suite passed 303 tests and deselected 29 slow cases. This check
covers parser compatibility, model regeneration and the local manuscript
checks. It does not reproduce tournament results.
