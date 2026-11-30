# AGENTS.md “Test Coverage” percentages

Many module `AGENTS.md` files include a **Current** coverage percentage. Those values are **not** automatically refreshed on every commit.

The Step 8 guide shows how to measure visualization coverage with its own tests.
[Visualization agent guide](../../../src/gnn/visualization/AGENTS.md)

Inline percentages are point-in-time snapshots. From the repository root, measure
the selected module against its own tests. For visualization, run the following command.

```bash
uv run --frozen --no-sync python -m pytest tests/visualization/ --cov=src/gnn/visualization --cov-report=term-missing
```

When updating a module’s AGENTS file, either refresh the number from the command output or replace it with the same “measure with pytest” pattern used in visualization.
