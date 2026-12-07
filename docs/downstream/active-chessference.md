# Active_Chessference

**Repository**: [`ActiveInferenceInstitute/Active_Chessference`](https://github.com/ActiveInferenceInstitute/Active_Chessference)
· **Default branch**: `main` · **Verified**: 2026-12-06 from origin `main` at `32cdc5e3` with read-only GitHub API calls.

## What it models

Chess and chess variants (for example hexapawn) as generative models for active
inference agents, with a preprint, *Chess as Generative Models*.

## GNN specification

[`.github/gnn-pin.json`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/32cdc5e31945893924a0994487a45f8511f63ddf/.github/gnn-pin.json)
lists all 14 committed specifications in `spec_files`, for example
`src/gnn_chess/models/hexapawn_m0_white.gnn.md`.

## Pinned GNN revision

The pin (schema `gnn-importer-pin/v1`) records tag `v5.4.0`, commit
`e2bba8ae2bb5c656558a59cfa5927229f3f4e436`, `recorded` 2026-12-01, and the
SHA-256 of seven upstream parser files. The installed runtime is the upstream
wheel pinned by URL and SHA-256 in `pyproject.toml`.

## Conformance and validation evidence

- [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/32cdc5e31945893924a0994487a45f8511f63ddf/.github/workflows/ci.yml)
  job `gnn-conformance` (`gnn conformance (pinned)`) runs `./run.sh gnn`; the
  arms are defined once in `scripts/gate.py`.
- [`.github/GNN.md`](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/32cdc5e31945893924a0994487a45f8511f63ddf/.github/GNN.md)
  names the pin, the revision and the job.

## Verification limits

File presence, pin contents and job names were read from origin on the date
above. GitHub Actions is disabled for the organization on that date, so no
hosted run of the job is claimed. Under GNN v6.0.0, all 14 specifications pass
the compliance gate; 13 fail the optional `--typecheck` arm because symbolic
dimensions (`π`, `num_legal_moves`, `num_board_states`, `num_attempts`) are not
declared as variables.
