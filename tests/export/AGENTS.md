# Export Tests Agent

## Overview
This directory owns pytest coverage for `src/gnn/export/`.

## Purpose
- Validate real export processors, round-trip behavior, and format-specific output contracts.
- Keep tests aligned with `src/gnn/export/AGENTS.md` and `src/gnn/export/README.md`.
- Do not place production implementation logic here.

## Verification
Run `uv run --frozen --extra dev --extra geo-infer python -m pytest tests/export/ -q --no-cov`
so H3 cases execute.

Gaussian interchange coverage lives in `test_geo_infer_gaussian.py` with the
three-state, two-observation, one-control `gaussian_rectangular.md` source.
Tests exercise strict extraction, explicit units/time, Step 7 metadata and source
containment, partial failures, default-format compatibility and CLI output.

`test_step7_geo_cli.py` runs the numbered Step 3/7 commands, verifies source
provenance, and rejects missing or duplicate physical metadata.

`test_geo_infer_cascadia.py` exports the real H3 Cascadia river-homing source
in `cascadia/` (byte copies of the GEO-INFER-ACT example fixtures), compares
it with the golden artifact through the API and the CLI, and checks B-axis
evidence, exact dyadic literals, H3 locality and notation-declared metadata.
The `test_homeward_export` parameter IDs select each reference, habit, cue,
movement or preference case independently. The two odor laws have exact
checks for the first observation, a tie, unsupported cues and the next prior.
The fixed cue sequence in `test_homeward_shared_cues_diverge_at_step_nine`
checks that matching first posteriors can separate under later observations.
Keep the prior, observations and intervening actions identical across filters.
The state-ID controls reject duplicates, mixed resolutions and uppercase IDs.
The 1/64 denominator bound applies to the reference. A custom
combination of two independent cues can have denominator 4,096.

`test_export_single_writer_family.py` checks that every `format_exporters`
entry point writes through the `formatters` writer family, that the Markdown
section dictionary reaches the graph and summary writers, that pickle exports
use `.pickle`, and that binary `.pkl` exports from earlier runs still read as
pickle while a text `.pkl` file stays Apple PKL.
