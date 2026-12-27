"""
Tests for the Stan renderer component of GNN.
"""

from pathlib import Path
from typing import Any

import pytest

from gnn.render.stan.stan_renderer import _stan_type, render_stan


def test_stan_type_mapping() -> Any:
    """Test mapping of GNN types and dimensions to Stan types."""
    assert _stan_type("real", []) == "real"
    assert _stan_type("int", []) == "int"
    assert _stan_type("float", [5]) == "vector[5]"
    assert _stan_type("double", [3, 4]) == "matrix[3, 4]"
    assert _stan_type("real", [2, 3, 4]) == "array[2] matrix[3, 4]"


def test_render_stan_basic() -> Any:
    """Test generation of basic Stan code."""
    variables: list[Any] = [
        {"name": "obs1", "dimensions": [5], "dtype": "real"},
        {"name": "theta", "dimensions": [3], "dtype": "real"},
    ]
    connections: list[Any] = [{"source": "theta", "target": "obs1", "directed": True}]

    code = render_stan(variables, connections, model_name="test_stan_model")

    assert "data {" in code
    assert "vector[5] obs1;" in code
    assert "parameters {" in code
    assert "vector[3] theta;" in code
    assert "model {" in code
    # The sketch records the edge as a comment; it deliberately does not
    # fabricate a `~ normal(...)` likelihood (see render_gnn_to_stan for the
    # runnable program).
    assert "// theta → obs1" in code
    assert "~ normal(" not in code
    assert "test_stan_model" in code


def test_render_stan_empty() -> Any:
    """Test generating Stan code with empty data."""
    code = render_stan([], [])

    assert "data {" in code
    assert "No observed variables declared" in code
    assert "parameters {" in code
    assert "No parameters declared" in code
    assert "model {" in code
    assert "No connections to model" in code


def test_stan_inference_profile_and_command_precedence(tmp_path: Path) -> None:
    import runpy

    from gnn.render import process_render

    model = Path(__file__).parents[2] / "input/gnn_files/discrete/two_state_bistable.md"
    source = tmp_path / "models"
    source.mkdir()
    (source / model.name).write_text(model.read_text())
    output = tmp_path / "render"
    assert process_render(
        source,
        output,
        frameworks=["stan", "thrml"],
        simulation_params={
            "stan": {"profile": "diagnostic", "sampling_seed": 191},
            "thrml": {"seed": 11},
        },
    )
    driver = next(output.rglob("*_stan.py"))
    cfg = runpy.run_path(str(driver))
    assert (cfg["CHAINS"], cfg["WARMUP"], cfg["DRAWS"]) == (4, 800, 1000)
    assert cfg["SAMPLING_SEED"] == 191 and cfg["RANDOM_SEED"] != 191
    assert "state_cost" in driver.with_suffix(".stan").read_text()
    assert (
        runpy.run_path(str(next(output.rglob("*_thrml.py"))))["PAYLOAD"]["sampling"][
            "seed"
        ]
        == 11
    )
    quick = tmp_path / "quick"
    assert process_render(source, quick, frameworks=["stan"])
    cfg = runpy.run_path(str(next(quick.rglob("*_stan.py"))))
    assert (cfg["CHAINS"], cfg["WARMUP"], cfg["DRAWS"]) == (1, 300, 300)
    assert cfg["SAMPLING_SEED"] == cfg["RANDOM_SEED"]
    assert (
        driver.with_suffix(".stan").read_bytes()
        == next(quick.rglob("*.stan")).read_bytes()
    )


def test_stan_simulation_option_bounds() -> None:

    from gnn.render.admission import admit_simulation_parameters

    for value in (0, 2**31, True, "1"):
        with pytest.raises(ValueError, match="sampling_seed"):
            admit_simulation_parameters({"stan": {"sampling_seed": value}})
    with pytest.raises(ValueError, match="profile"):
        admit_simulation_parameters({"stan": {"profile": "unchecked"}})
    with pytest.raises(ValueError, match="requires selecting"):
        admit_simulation_parameters(
            {"stan": {"profile": "diagnostic"}}, frameworks=["jax"]
        )
