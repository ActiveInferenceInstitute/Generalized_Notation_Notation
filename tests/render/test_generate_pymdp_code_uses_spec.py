"""generate_pymdp_code renders the spec's own matrices (core-036)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from gnn.render import generate_pymdp_code
from gnn.render.pymdp.pymdp_renderer import parse_gnn_markdown

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "input" / "gnn_files" / "discrete" / "actinf_pomdp_agent.md"


def _spec() -> dict[str, Any]:
    spec = parse_gnn_markdown(MODEL.read_text(encoding="utf-8"), MODEL)
    assert spec is not None
    return spec


def _embedded(code: str, name: str) -> Any:
    for node in ast.walk(ast.parse(code)):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in generated code")


def test_output_matrices_equal_the_spec(tmp_path: Path) -> None:
    spec = _spec()
    out = tmp_path / "agent.py"
    code = generate_pymdp_code(spec, out)
    assert out.read_text(encoding="utf-8") == code
    initial = spec["initialparameterization"]
    assert _embedded(code, "A_data") == initial["A"]
    assert _embedded(code, "B_data") == initial["B"]
    assert _embedded(code, "D_data") == initial["D"]
    assert "0.33, 0.33, 0.33" not in code


@pytest.mark.parametrize("missing", ["A", "B", "D"])
def test_missing_spec_matrix_raises(missing: str) -> None:
    spec = _spec()
    spec["initialparameterization"] = {
        k: v for k, v in spec["initialparameterization"].items() if k != missing
    }
    with pytest.raises(ValueError, match=f"missing POMDP matrices {missing}"):
        generate_pymdp_code(spec)
