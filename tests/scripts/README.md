# tests/scripts

Contract tests for the repository's own gate scripts, loaded as modules rather
than imported as packages: the audit line-bands ratchet, the stdlib-shadow
guard (COMP-010, `docs/standards/composability.md`), the numbered thin
orchestrator line caps, and the importer registry checks.

```bash
uv run --frozen --no-sync python -m pytest tests/scripts/ -q
```
