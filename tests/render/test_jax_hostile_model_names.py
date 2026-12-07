"""JAX rendering must emit valid Python whatever the ModelName contains."""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.render.jax import jax_renderer
from gnn.render.jax.jax_combined_generator import _model_class_prefix
from gnn.render.jax.jax_spec_extract import _jax_model_name
from gnn.render.pomdp_processor import pomdp_to_gnn_spec

GNN_FILES = Path(__file__).resolve().parents[2] / "input" / "gnn_files"

HOSTILE_NAMES = [
    'The "Explorer" Agent',
    "O'Brien's agent",
    "Two\nlines",
    "Brace {not_a_field} name",
    "Back\\slash",
    'Triple """ quote',
]


@pytest.mark.parametrize("name", HOSTILE_NAMES)
@pytest.mark.parametrize(
    "rel", ["discrete/actinf_pomdp_agent.md", "structured/factorized_posterior.md"]
)
def test_rendered_jax_compiles_for_hostile_names(
    tmp_path: Path, rel: str, name: str
) -> None:
    pomdp = extract_pomdp_from_file(GNN_FILES / rel, strict_validation=True)
    assert pomdp is not None
    spec = pomdp_to_gnn_spec(pomdp)
    spec["model_name"] = name
    spec["name"] = name
    script = tmp_path / "model_jax.py"
    success, message, _paths = jax_renderer.render_gnn_to_jax(spec, script)
    assert success, message
    compile(script.read_text(encoding="utf-8"), str(script), "exec")


def test_label_keeps_ordinary_punctuation_and_unicode() -> None:
    name = "Factored Continuous LGSSM (Two Independent Factors) μ-状态"
    assert _jax_model_name({"model_name": name}, "M") == (
        "Factored_Continuous_LGSSM_(Two_Independent_Factors)_μ-状态"
    )


def test_combined_class_prefix_is_an_identifier() -> None:
    assert _model_class_prefix("Active_Inference_Agent") == "Active_Inference_Agent"
    for name in ["Curiosity-Driven_Agent", "2nd(model)", "--"]:
        assert f"{_model_class_prefix(name)}Combined".isidentifier()


def test_unparseable_generated_code_is_reported_as_failure(tmp_path: Path) -> None:
    script = tmp_path / "broken.py"
    success, message, paths = jax_renderer._render_to_path(
        lambda _spec, _opts: "def broken(:\n", "JAX", {}, script, None
    )
    assert not success
    assert "rendering failed" in message
    assert paths == [] and not script.exists()
