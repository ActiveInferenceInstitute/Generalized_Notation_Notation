"""A model name is data: it must never become Julia source in rendered scripts.

Julia interpolates ``$name`` and ``$(expr)`` inside double-quoted strings, so a
``## ModelName`` such as ``Evil $(run(`cmd`))`` used to execute ``cmd`` when the
generated RxInfer.jl script ran, and a newline in the name injected a source
line through the ``# Generated from GNN Model:`` header. Pure Python: these
tests inspect the generated text and need no Julia.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.render.activeinference_jl.activeinference_renderer import (
    render_gnn_to_activeinference_jl,
)
from gnn.render.naming import julia_string_literal
from gnn.render.pomdp_processor import pomdp_to_gnn_spec
from gnn.render.rxinfer.rxinfer_renderer import render_gnn_to_rxinfer

GNN_FILES = Path(__file__).resolve().parents[2] / "input" / "gnn_files"

HOSTILE_NAME = 'Evil $(run(`touch pwned`)) "q" $x\nprintln("INJECTED")'

# One exemplar per RxInfer strategy that renders natively.
RXINFER_EXEMPLARS = [
    "discrete/actinf_pomdp_agent.md",  # flat
    "structured/factorized_posterior.md",  # factored
    "learning/dirichlet_likelihood_learning.md",  # learning
    "continuous/continuous_navigation.md",  # continuous
    "continuous/independent_gaussian_agents.md",  # multi-agent
]


def _hostile_spec(rel: str) -> dict:
    pomdp = extract_pomdp_from_file(GNN_FILES / rel, strict_validation=True)
    assert pomdp is not None, rel
    spec = pomdp_to_gnn_spec(pomdp, native_agents=True)
    spec["model_name"] = HOSTILE_NAME
    spec["name"] = HOSTILE_NAME
    return spec


def _assert_name_is_inert(code: str) -> None:
    lines = code.splitlines()
    # The newline in the name never starts a source line of its own.
    assert not any(line.strip().startswith('println("INJECTED")') for line in lines)
    # Outside comments, every occurrence of the interpolation payload is escaped.
    source = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    for marker in ("$(run(", "$x"):
        start = 0
        while (index := source.find(marker, start)) != -1:
            context = source[max(0, index - 60) : index + 40]
            assert source[index - 1] == "\\", f"unescaped {marker!r}: {context!r}"
            start = index + 1


def test_julia_string_literal_escapes_quotes_newlines_and_interpolation() -> None:
    literal = julia_string_literal(HOSTILE_NAME)
    assert "\n" not in literal
    assert literal.startswith('"') and literal.endswith('"')
    assert "\\$(run(" in literal and "\\$x" in literal
    # Removing the Julia-only escape gives back plain JSON.
    assert json.loads(literal.replace("\\$", "$")) == HOSTILE_NAME


@pytest.mark.parametrize("rel", RXINFER_EXEMPLARS)
def test_rxinfer_scripts_treat_model_name_as_data(rel: str, tmp_path: Path) -> None:
    script = tmp_path / "model_rxinfer.jl"
    success, message, _warnings = render_gnn_to_rxinfer(_hostile_spec(rel), script)
    assert success, message
    _assert_name_is_inert(script.read_text(encoding="utf-8"))


def test_activeinference_jl_script_treats_model_name_as_data(tmp_path: Path) -> None:
    script = tmp_path / "model_activeinference.jl"
    success, message, _artifacts = render_gnn_to_activeinference_jl(
        _hostile_spec("discrete/actinf_pomdp_agent.md"), script
    )
    assert success, message
    _assert_name_is_inert(script.read_text(encoding="utf-8"))
