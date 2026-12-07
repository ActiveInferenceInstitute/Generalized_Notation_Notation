"""core-015: the schema validator reads nested matrix literals as numbers."""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.schema_validator import validate_gnn_file_comprehensive
from gnn.schema_validator.section_parsers import SectionParsersMixin

ROOT = Path(__file__).resolve().parents[2]


def _parse(value: str):
    return SectionParsersMixin.__new__(SectionParsersMixin)._parse_matrix_or_tuple(
        value
    )


@pytest.mark.parametrize(
    "literal, expected",
    [
        ("{((1.0, -0.4))}", [[1.0, -0.4]]),
        (
            "{((0.8,0.1),(0.1,0.1),(0.1,0.8))}",
            [[0.8, 0.1], [0.1, 0.1], [0.1, 0.8]],
        ),
        ("{(0.9,0.1),(0.2,0.8)}", [[0.9, 0.1], [0.2, 0.8]]),
    ],
)
def test_nested_literals_parse_to_numbers(literal: str, expected) -> None:
    assert _parse(literal) == expected


def test_single_tuple_and_symbolic_literals_keep_previous_shape() -> None:
    assert _parse("{(0.5,0.5)}") == (0.5, 0.5)
    symbolic = _parse("{(a,b),(c,d)}")
    assert isinstance(symbolic, list) and len(symbolic) == 2


def test_continuous_example_has_no_false_dimension_warning() -> None:
    path = ROOT / "input/gnn_files/continuous/independent_gaussian_agents.md"
    result = validate_gnn_file_comprehensive(str(path))
    assert not any("H_agent2" in warning for warning in result.warnings)


def test_empty_matrix_parameter_does_not_crash(tmp_path: Path) -> None:
    model = tmp_path / "empty.md"
    model.write_text(
        "## GNNSection\nEmpty\n\n## ModelName\nEmpty\n\n## StateSpaceBlock\n"
        "A_m0[2,2,type=float]\n\n## Connections\n\n"
        "## InitialParameterization\nA_m0=[]\n\n## Time\nStatic\n"
    )
    result = validate_gnn_file_comprehensive(str(model))
    assert not any("exception" in error.lower() for error in result.errors)
