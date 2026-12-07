"""Markdown round trip keeps list options; float spellings parse as float (core-032)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from gnn.parsers.common import DataType
from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.parsers.markdown_serializer import MarkdownSerializer

ROOT = Path(__file__).resolve().parents[2]


def _options(content: str) -> dict[str, object]:
    result = MarkdownGNNParser().parse_string(content)
    assert result.model is not None
    return {p.name: p.value for p in result.model.parameters}


def test_tmaze_list_option_survives_round_trip() -> None:
    source = next((ROOT / "input" / "gnn_files").rglob("tmaze_epistemic.md"))
    content = source.read_text(encoding="utf-8")
    model = MarkdownGNNParser().parse_string(content).model
    assert model is not None
    before = {p.name: p.value for p in model.parameters}
    assert before["terminal_locations"] == [1, 2]
    after = _options(MarkdownSerializer().serialize(model))
    assert after["terminal_locations"] == [1, 2]
    assert isinstance(after["terminal_locations"], list)


def _variable_type(declaration: str) -> DataType:
    content = f"## ModelName\nT\n\n## StateSpaceBlock\n{declaration}\n"
    result = MarkdownGNNParser().parse_string(content)
    assert result.model is not None
    return result.model.variables[0].data_type


@pytest.mark.parametrize("spelling", ["double", "float32", "float64", "real"])
def test_float_spellings_are_float(spelling: str) -> None:
    assert _variable_type(f"x[2,type={spelling}]") is DataType.FLOAT


def test_unknown_type_keeps_categorical_policy_but_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gnn.parsers.markdown_parser"):
        assert _variable_type("x[2,type=custom]") is DataType.CATEGORICAL
    assert any(
        "Unknown variable type 'custom'" in r.getMessage() for r in caplog.records
    )
