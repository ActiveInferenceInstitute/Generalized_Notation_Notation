# bench/

One harness: `mcp_wrapper_metric.py` (MAJ-06) — the deterministic, offline
measurement of MCP dispatcher consolidation. It is not part of the pipeline and
not part of the test suite.

Run it from the repository root inside the frozen project environment
(`uv sync --frozen --extra dev` first). With another interpreter, optional MCP
modules fail to import, the live tool count drops and the harness reports
drift that is not real.

```bash
uv run --frozen --no-sync python bench/mcp_wrapper_metric.py
```

It prints `METRIC wrapper_loc=…`, `METRIC wrapper_count=…` and
`METRIC mcp_tool_count=…` and exits with:

| Code | Meaning |
|------|---------|
| 0 | Metrics emitted; the live MCP surface matches `src/gnn/mcp/audit_report.json` |
| 2 | Surface drift against the committed audit report (details on stderr) |
| 3 | Harness error (source scan or registry import failure) |
