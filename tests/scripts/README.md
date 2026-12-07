# tests/scripts

Contract tests for the repository's own gate and audit scripts, loaded as
modules rather than imported as packages.

| Test | Script | Runs in |
|------|-------------|---------|
| `test_audit_line_bands.py` | `audit_line_bands.py` (line-count bands) | on demand |
| `test_audit_declared_reading.py` | `audit_declared_reading.py` (declared-reading audit) | on demand |
| `test_stdlib_shadow_guard.py` | `check_stdlib_shadow_guard.py` (COMP-010, `docs/standards/composability.md`) | local-gates.yml, `just shadow-guard` |
| `test_check_thin_orchestrators.py` | `check_thin_orchestrators.py` | `./run.sh preflight`, local-gates.yml |
| `test_audit_validate_surface.py` | `audit_validate_surface.py` (with a ratchet on its non-canonical count) | local-gates.yml |
| `test_check_distribution_artifacts.py` | `check_distribution_artifacts.py` | installed-platforms.yml |
| `test_check_release_bundle.py` | `check_release_bundle.py` | release procedure, step 4 |
| `test_check_pair_pin_freshness.py` | `check_pair_pin_freshness.py` | pair-pin-freshness.yml |
| `test_importer_registry_online.py`, `test_importer_registry_workflows.py` | `check_importer_registry.py` | `./run.sh docs` |

```bash
uv run --frozen --no-sync python -m pytest tests/scripts/ -q
```
