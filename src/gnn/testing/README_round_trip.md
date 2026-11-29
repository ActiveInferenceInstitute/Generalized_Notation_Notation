# GNN round-trip testing

## Scope

[`round_trip_tester.py`](round_trip_tester.py) exercises **parse → serialize → parse** for a reference Markdown model and compares semantic content. Canonical counts (**23** enum formats, **22** serializers, round-trip list): **[../SPEC.md](../SPEC.md)**.

**Default `test_formats`:** **21** strings — **`markdown`** plus **20** conversion targets. **`ebnf`** and **`pnml`** are not in that list (`pnml` commented out; **EBNF** shares the BNF / `GrammarSerializer` path).

**Registries:** [`parsers/system.py`](../parsers/system.py) — **23** parsers, **22** serializers (no PNML serializer entry).

## Status

The report records a conversion result and a separate semantic verdict for
each target. `verified` means the `gnn-model-semantics/v1` projections match.
`lossy` names the changed fields, `unavailable` means a target reader is absent,
and `failed` records a conversion or reparse error. `unverified` identifies a
conversion without an evaluated projection. The structural checksum is retained
for comparing earlier reports.

## Configuration

Edit `FORMAT_TEST_CONFIG` and `REFERENCE_CONFIG` in [`round_trip_config.py`](round_trip_config.py):

- `test_formats` — which formats to exercise (must stay consistent with docs when you change it).
- `reference_file` — default `input/gnn_files/discrete/actinf_pomdp_agent.md` in a source checkout. An installed wheel uses its bundled `gnn_examples/actinf_pomdp_agent.md` when the repository fixture is unavailable.

`TEST_BEHAVIOR_CONFIG` controls checksums, timeouts, and cross-format validation.

## Embedded model data

Serializers embed JSON model snapshots in comments (or equivalent) so the second parse can restore fields that would otherwise be lossy. Patterns live in the various `*_serializer.py` files under [`../parsers/`](../parsers/).

Semantic verification covers the reparsed GNN model. Native source or formal
toolchain claims require their own tests.

## Running

```bash
# From repo root (example)
uv run --extra dev python -m pytest tests/testing/ -q
```

The former `test_round_trip.py` main-block runner (standalone report/JSON
export) was retired with the test-file split; use the pytest suite or
instantiate `GNNRoundTripTester` directly from `round_trip_tester.py`.

## Historical note

Round-trip pass rates for the reference model were improved in stages (early 2025); the current default list and embedded-data approach are the maintained baseline. Treat performance and checksum lines in old notes as **non-authoritative** unless reproduced with the same harness revision and machine.

---

**Maintained with:** `src/gnn/testing/round_trip_tester.py` + `tests/testing/`
**See also:** [`alignment_status.md`](alignment_status.md), [`../SPEC.md`](../SPEC.md)
