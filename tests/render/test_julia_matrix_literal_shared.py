"""core-040: one Julia matrix literal helper shared by both Julia renderers."""

from __future__ import annotations

from gnn.render import naming
from gnn.render.activeinference_jl import activeinference_renderer
from gnn.render.rxinfer import _strategies_multiagent


def test_renderers_use_the_shared_helper() -> None:
    assert activeinference_renderer.julia_matrix_literal is naming.julia_matrix_literal
    assert _strategies_multiagent.julia_matrix_literal is naming.julia_matrix_literal


def test_literal_is_float64_matrix_syntax() -> None:
    assert naming.julia_matrix_literal([[1, 0.5], [0, 2]]) == "[1.0 0.5; 0.0 2.0]"
    assert naming.julia_matrix_literal([]) == "[]"
