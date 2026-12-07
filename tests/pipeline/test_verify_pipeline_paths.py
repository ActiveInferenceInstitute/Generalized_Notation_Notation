"""gnn.pipeline.verify_pipeline checks the real package layout (core-009)."""

from __future__ import annotations

import pytest

from gnn.pipeline import verify_pipeline


@pytest.mark.unit
def test_discovers_all_25_step_scripts() -> None:
    result = verify_pipeline.verify_pipeline_discovery()
    assert result["success"] is True, result
    assert result["found_count"] == 25


@pytest.mark.unit
@pytest.mark.parametrize(
    "check",
    [
        "verify_step_files",
        "verify_mcp_integration",
        "verify_test_modules",
        "verify_module_imports",
    ],
)
def test_layout_checks_pass_on_a_checkout(check: str) -> None:
    result = getattr(verify_pipeline, check)()
    assert result["success"] is True, result


@pytest.mark.unit
def test_main_exits_zero() -> None:
    assert verify_pipeline.main() == 0
