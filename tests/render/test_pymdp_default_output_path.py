"""core-045/core-052: the default pymdp output path stays inside output/pymdp_simulations/."""

from __future__ import annotations

import ast
import os
from pathlib import Path, PureWindowsPath

import pytest

from gnn.render.pymdp.pymdp_renderer import render_gnn_to_pymdp
from gnn.render.pymdp.pymdp_templates import _default_output_path
from tests.render.test_native_pymdp_generated_consumers_410 import (
    authored_model,
    default_output_expression,
)

BASE = Path("output/pymdp_simulations")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("../x", ".._x"),
        ("a/../../etc", "a_.._.._etc"),
        ("..", "GNN_Model"),
        (".", "GNN_Model"),
        ("", "GNN_Model"),
        ("Asymmetric observations Ω", "Asymmetric observations Ω"),
        ("..\\x", ".._x"),
        ("C:\\x", "C__x"),
        ("C:", "C_"),
        ("\\\\server\\share", "__server_share"),
    ],
)
def test_default_output_path_cannot_leave_base(name: str, expected: str) -> None:
    path = Path(_default_output_path(name))
    assert path == BASE / expected
    assert path.parent == BASE
    # core-052: the same string stays inside the base under Windows path rules.
    windows = PureWindowsPath(_default_output_path(name))
    assert windows.parent == PureWindowsPath(BASE)
    assert not windows.drive


@pytest.mark.parametrize("mode", ["pipeline", "standalone"])
def test_rendered_runner_default_path_for_traversal_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    spec = authored_model()
    spec["model_name"] = "../x"
    script = tmp_path / "runner.py"
    assert render_gnn_to_pymdp(spec, script, {"mode": mode})[0]
    tree = ast.parse(script.read_text())
    monkeypatch.delenv("PYMDP_OUTPUT_DIR", raising=False)
    expression = ast.Expression(default_output_expression(tree, mode))
    generated = eval(compile(expression, str(script), "eval"), {"Path": Path, "os": os})
    assert generated == BASE / ".._x"
