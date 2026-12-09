# FEP_Evolution

**Repository**: [`ActiveInferenceInstitute/FEP_Evolution`](https://github.com/ActiveInferenceInstitute/FEP_Evolution)
· **Default branch**: `main` · **Verified**: 2026-12-09 from origin `main` at `0a82f52d` with read-only GitHub API calls.

## What it models

An evolutionary active inference codebase whose authored models live in
`models/`. The repository records how those models consume the upstream GNN
parser and runtime in `docs/reproduction/gnn-current-integration.md`.

## GNN specification

There is no `.gnn.md` corpus; the GNN surface is the authored models read
through the pinned upstream package. The repository is therefore a `contract`
row, not a `spec` row: it records the consumed revision in its own configuration
rather than publishing a specification count.

## Pinned GNN revision

[`config/upstream_sources.json`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/0a82f52d6c15f4954868bcd6e9a801e03d46ed8d/config/upstream_sources.json)
entry `gnn` records:

- repository `ActiveInferenceInstitute/Generalized_Notation_Notation`
- release `v6.0.0`
- revision `574a43ed25670d52e1e6c0a8418ab25cb2f47041`
- SHA-256 owner hashes for the executed GNN sources, including
  `src/gnn/__init__.py`, the runtime-safety and extraction modules,
  `src/gnn/execute/jax/semantic_runner.py`, `pyproject.toml` and `CITATION.cff`

The pin is content-hash custody, not a `gnn-importer-pin/v1` file and not a
shared-reader pin. The source was verified in
[FEP_Evolution #8](https://github.com/ActiveInferenceInstitute/FEP_Evolution/pull/8).

## Conformance and validation evidence

- [`.github/workflows/ci.yml`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/0a82f52d6c15f4954868bcd6e9a801e03d46ed8d/.github/workflows/ci.yml)
  job `numerical` (`numerical GNN verification (pinned)`) checks GNN out at the
  pinned revision into `.upstream/gnn` and runs the numerical verification gate.
- [`.github/GNN.md`](https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/0a82f52d6c15f4954868bcd6e9a801e03d46ed8d/.github/GNN.md)
  names the pin, the revision and the job.
- Local arm, from `.github/GNN.md`:

```bash
GNN_ROOT=<gnn-checkout> PYTHONPATH=src MPLBACKEND=Agg \
  uv run --frozen --no-sync python -m scripts.verify numerical
```

## Verification limits

File presence, pin contents, owner hashes and job names were read from origin on
the date above. GitHub Actions is disabled for the organization, so no hosted
run of the `numerical` job is claimed. The local arm must be run against a GNN
checkout at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`; a run against another
revision is not evidence for this pin.
