"""coerce_step_exit_code: mapping results and out-of-range integers."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from gnn.model_registry import process_model_registry
from gnn.utils.errors.error_handling import coerce_step_exit_code

LOGGER = logging.getLogger("test.exit_codes")


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"success": True, "processed": 3}, 0),
        ({"success": False, "processed": 3}, 1),
        ({"success": "yes"}, 1),
        ({"success": False, "exit_code": 2}, 2),
        ({"success": True, "exit_code": 1}, 1),
        # A mapping with neither key keeps the historical truthiness rule.
        ({"processed": 3}, 0),
        (True, 0),
        (False, 1),
        (0, 0),
        (1, 1),
        (2, 2),
        (256, 1),
        (-1, 1),
        (3, 3),
        (255, 255),
    ],
)
def test_coerce_step_exit_code(result: object, expected: int) -> None:
    assert coerce_step_exit_code(result, "probe", LOGGER) == expected


def test_out_of_range_code_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="test.exit_codes"):
        assert coerce_step_exit_code(256, "probe", LOGGER) == 1
    assert "outside the 0-255 process exit range" in caplog.text


_MODEL = "## ModelName\nProbe\n\n## StateSpaceBlock\ns[2,1,type=float]\n"


def test_model_registry_reports_failed_registrations(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "good.md").write_text(_MODEL, encoding="utf-8")
    (models / "bad.md").write_bytes(b"\xff\xfe not utf-8 \xff")

    partial = process_model_registry(models, tmp_path / "out_partial")
    assert partial["success"] is False
    assert partial["failed_registrations"] == 1
    assert coerce_step_exit_code(partial, "4_model_registry.py") == 2

    (models / "good.md").unlink()
    failed = process_model_registry(models, tmp_path / "out_failed")
    assert coerce_step_exit_code(failed, "4_model_registry.py") == 1


def test_model_registry_clean_run_succeeds(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "good.md").write_text(_MODEL, encoding="utf-8")
    result = process_model_registry(models, tmp_path / "out")
    assert result["success"] is True
    assert result["exit_code"] == 0
    assert coerce_step_exit_code(result, "4_model_registry.py") == 0
