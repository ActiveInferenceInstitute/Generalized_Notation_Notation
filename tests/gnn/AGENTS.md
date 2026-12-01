# GNN Tests Agent

## Overview
This directory owns pytest coverage for `src/gnn/`.

## Purpose
- Validate real GNN parsing, schema validation, cross-format processing, and adversarial cases.
- Keep tests aligned with `src/gnn/AGENTS.md` and `README.md`.
- Do not place production implementation logic here.

`test_matrix_literal.py` pins the shared matrix-literal grammar
(`gnn.schemas.matrix_literal`), its declaration-directed reading, and that the
Markdown parser, `gnn.extract` and the `gnn.schema` dimension check read every
numeric `InitialParameterization` value of `input/gnn_files` identically.

`test_section_compliance_surfaces.py` pins the two levels of
`gnn.schemas.section_contract`, compliance reporting in `gnn validate` and both
language servers (`GNN-W004`), and the section diagnostic-provider hook
(`gnn.schema.register_diagnostic_provider`).

## Verification
Run `uv run --extra dev python -m pytest tests/gnn/ -q`.
