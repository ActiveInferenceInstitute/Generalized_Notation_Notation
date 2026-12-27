"""Continuous (linear-Gaussian) branch of the JAX / NumPyro / PyTorch / Stan /
ngc-learn renderers.
Builds the continuous ``gnn_spec`` by hand (the shape ``render.pomdp_processor``
emits for ``model_kind == "continuous"``), renders each backend, and executes
the generated scripts. ngclearn is marker-gated to py3.12 and absent from the
dev venv: its scripts are compiled, and the damped oscillator also runs when
the ``ngclearn`` extra is installed. Optional-backend execution is gated by
the registered ``needs_torch``/``needs_cmdstan`` markers (see
tests/helpers/toolchain_probes.py), not by in-file skips.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import py_compile
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, cast

import numpy as np
import pytest

from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.render.continuous_common import extract_continuous_spec, is_continuous_spec
from gnn.render.jax.jax_renderer import render_gnn_to_jax
from gnn.render.ngclearn.ngclearn_renderer import render_gnn_to_ngclearn
from gnn.render.numpyro.numpyro_renderer import render_gnn_to_numpyro
from gnn.render.pomdp_processor import pomdp_to_gnn_spec
from gnn.render.pytorch.pytorch_renderer import render_gnn_to_pytorch
from gnn.render.stan.stan_renderer import render_gnn_to_stan

T = 8

REPO = Path(__file__).resolve().parents[2]
CONTINUOUS_DIR = REPO / "input" / "gnn_files" / "continuous"
NEW_EXEMPLAR_STEM = "damped_oscillator_bias"
NEW_EXEMPLAR_FILE = CONTINUOUS_DIR / f"{NEW_EXEMPLAR_STEM}.md"
NEW_EXEMPLAR_TIMESTEPS = 12


def _spec(with_control: bool) -> Dict[str, Any]:
    initial: Dict[str, Any] = {
        "F": [[1.0, 0.1], [0.0, 0.9]],
        "H": [[1.0, 0.0], [0.0, 1.0]],
        "Q": [[0.05, 0.0], [0.0, 0.05]],
        "R": [[0.1, 0.0], [0.0, 0.1]],
        "prior_mean": [0.0, 0.0],
        "prior_cov": [[0.5, 0.0], [0.0, 0.5]],
    }
    if with_control:
        initial["goal_mean"] = [1.0, 0.0]
        initial["control_gain"] = 0.3
    return {
        "name": "Test Continuous",
        "model_name": "Test Continuous",
        "gnn_section": "ActInfContinuous",
        "model_kind": "continuous",
        "initialparameterization": initial,
        "model_parameters": {"num_timesteps": T, "dt": 0.1, "random_seed": 7},
    }


def _run(
    script: Path, env_var: str, out: Path, python: str = sys.executable
) -> Dict[str, Any]:
    env = dict(os.environ, **{env_var: str(out)})
    proc = subprocess.run(
        [python, str(script)], capture_output=True, text=True, env=env, timeout=600
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return cast(
        Dict[str, Any], json.loads((out / "simulation_results.json").read_text())
    )


def _assert_schema(
    res: Dict[str, Any],
    framework: str,
    with_control: bool,
    dims: int = 2,
    timesteps: int = T,
    sensors: int = 2,
) -> None:
    assert res["framework"] == framework
    assert res["model_kind"] == "continuous"
    assert res["num_states"] == dims and res["num_observations"] == sensors
    assert len(res["beliefs"]) == timesteps and len(res["beliefs"][0]) == dims
    assert (
        len(res["posterior_cov"]) == timesteps and len(res["posterior_cov"][0]) == dims
    )
    assert len(res["controls"]) == timesteps
    assert res["actions"] == [] and res["observations"] == []
    assert res["validation"]["all_valid"] is True
    if with_control:
        assert any(abs(c) > 0 for row in res["controls"] for c in row)
    else:
        assert all(c == 0.0 for row in res["controls"] for c in row)


def test_detection_and_extraction() -> None:
    spec = extract_continuous_spec(_spec(True))
    assert is_continuous_spec(_spec(False))
    assert spec.n == 2 and spec.m == 2 and spec.has_control
    assert not extract_continuous_spec(_spec(False)).has_control


@pytest.mark.parametrize("with_control", [True, False])
def test_jax_continuous_renders_and_runs(tmp_path: Path, with_control: bool) -> None:
    ok, msg, arts = render_gnn_to_jax(_spec(with_control), tmp_path / "m_jax.py")
    assert ok, msg
    res = _run(Path(arts[0]), "GNN_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "jax", with_control)
    assert "jax_version" in res


def _ou_runner(tmp_path: Path, seed: int, **changes: float) -> Dict[str, Any]:
    """Unit-rate, stationary scalar OU channel, with unit sensor variance."""
    values = {"F": math.exp(-1), "Q": -math.expm1(-2)}
    assert changes.keys() <= values.keys()
    values.update(changes)
    spec = _spec(False)
    spec["initialparameterization"] = {
        "F": [[values["F"]]],
        "Q": [[values["Q"]]],
        "H": [[1.0]],
        "R": [[1.0]],
        "prior_mean": [0.0],
        "prior_cov": [[1.0]],
    }
    spec["model_parameters"] = {"num_timesteps": T, "dt": 1.0, "random_seed": seed}
    ok, msg, artifacts = render_gnn_to_jax(spec, tmp_path / "ou.py")
    assert ok, msg
    result = _run(Path(artifacts[0]), "GNN_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(result, "jax", False, dims=1, timesteps=T, sensors=1)
    assert result["dtype"] == "float64"
    assert result["random_seed"] == seed
    return result


def _ou_condition(observations: list[list[float]], index: int) -> tuple[float, float]:
    """Condition the stationary Gaussian directly, without a filtering recursion."""
    times = np.arange(len(observations))
    covariance = np.exp(-np.abs(times[:, None] - times[None, :]))
    # X has variance 1. Independent unit noise adds I only to Cov(Y,Y).
    cross = covariance[index]
    weights = np.linalg.solve(covariance + np.eye(len(times)), cross)
    return float(weights @ np.asarray(observations)[:, 0]), float(1 - weights @ cross)


@pytest.mark.parametrize("seed", [7, 42])
def test_ou_predictions_match_joint_conditioning(tmp_path: Path, seed: int) -> None:
    result = _ou_runner(tmp_path, seed)
    observations = result["observations_continuous"]
    assert result["conditioning_horizon"] == list(range(1, T + 1))
    assert len(observations) == T
    # Include each observation once. Conditioning on the entire path instead
    # would return smoothed early estimates and give a smaller first variance.
    for i in range(T):
        expected = _ou_condition(observations[: i + 1], i)
        actual = result["beliefs"][i][0], result["posterior_cov"][i][0][0]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    _, smoothed = _ou_condition(observations, 0)
    assert smoothed < result["posterior_cov"][0][0][0] - 1e-3


@pytest.mark.parametrize("coefficient", ["F", "Q"])
def test_ou_initial_update_cannot_detect_wrong_dynamics(
    tmp_path: Path, coefficient: str
) -> None:
    result = _ou_runner(tmp_path, 42, **{coefficient: 0.5})
    observations = result["observations_continuous"]
    # Compare with the reference law at this run's own observations, so
    # a different draw cannot explain the discrepancy in the variance.
    mean, variance = _ou_condition(observations[:1], 0)
    first = result["beliefs"][0][0], result["posterior_cov"][0][0][0]
    np.testing.assert_allclose(first, (mean, variance), rtol=0, atol=1e-12)
    _, expected = _ou_condition(observations[:2], 1)
    assert abs(result["posterior_cov"][1][0][0] - expected) > 1e-3
    f = 0.5 if coefficient == "F" else math.exp(-1)
    q = 0.5 if coefficient == "Q" else -math.expm1(-2)
    prediction = f**2 / 2 + q
    assert result["posterior_cov"][1][0][0] == pytest.approx(
        prediction / (1 + prediction), abs=1e-12
    )


def test_ou_transition_sign_is_invisible_to_the_variance(tmp_path: Path) -> None:
    """Use the same observations for the negative and positive transition laws."""
    f = math.exp(-1)
    result = _ou_runner(tmp_path, 42, F=-f)
    y = result["observations_continuous"]
    for i in range(T):
        _, variance = _ou_condition(y[: i + 1], i)
        assert result["posterior_cov"][i][0][0] == pytest.approx(variance, abs=1e-12)
    positive, _ = _ou_condition(y[:2], 1)
    difference = positive - result["beliefs"][1][0]
    expected = f * y[0][0] / (2 - f**2 / 2)
    assert abs(expected) > 1e-3
    assert difference == pytest.approx(expected, abs=1e-12)


def test_numpyro_continuous_renders_and_runs_nuts(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_numpyro(_spec(True), tmp_path / "m_numpyro.py")
    assert ok, msg
    res = _run(Path(arts[0]), "NUMPYRO_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "numpyro", True)
    assert len(res["mcmc_posterior_means"]) == T
    assert res["mcmc_r_hat_max"] < 1.2
    assert res["validation"]["mcmc_finite"] is True


@pytest.mark.needs_torch
def test_pytorch_continuous_renders(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_pytorch(_spec(True), tmp_path / "m_pytorch.py")
    assert ok, msg
    code = Path(arts[0]).read_text()
    assert "torch.distributions.MultivariateNormal" in code
    assert "GOAL_MEAN_RAW = [1.0, 0.0]" in code
    res = _run(Path(arts[0]), "PYTORCH_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "pytorch", True)


@pytest.mark.needs_cmdstan
def test_stan_continuous_program_and_driver(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_stan(_spec(True), tmp_path / "m_stan.py")
    assert ok, msg
    driver, program = Path(arts[0]), Path(arts[1])
    assert program.suffix == ".stan" and driver.suffix == ".py"
    text = program.read_text()
    assert "multi_normal_lpdf" in text and "obs_noise_scale" in text
    res = _run(driver, "STAN_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "stan", True)
    assert res["validation"]["rhat_ok"] is True


def _rows(matrix: Any) -> list[list[float]]:
    """Normalize parsed matrix rows (tuples from the GNN literal parser)."""
    return [[float(v) for v in row] for row in matrix]


def _file_spec() -> Dict[str, Any]:
    """Spec for the new exemplar, built through the real file pipeline path."""
    pomdp = extract_pomdp_from_file(NEW_EXEMPLAR_FILE, strict_validation=True)
    assert pomdp is not None and pomdp.model_kind == "continuous"
    assert pomdp.num_states == 3 and pomdp.num_observations == 2
    assert pomdp.passive_model is True
    spec = cast(Dict[str, Any], pomdp_to_gnn_spec(pomdp))
    assert spec["model_kind"] == "continuous"
    return spec


def test_damped_oscillator_bias_file_spec_and_shapes() -> None:
    """The new exemplar extracts with 3 states / 2 observations and exact matrices."""
    spec = _file_spec()
    initial = spec["initialparameterization"]
    assert _rows(initial["F"]) == [
        [1.0, 0.1, 0.0],
        [-0.09, 0.99, 0.0],
        [0.0, 0.0, 0.95],
    ]
    assert _rows(initial["H"]) == [[1.0, 0.0, 1.0], [0.0, 1.0, 0.5]]
    assert _rows(initial["Q"]) == [
        [0.01, 0.002, 0.0],
        [0.002, 0.01, 0.0],
        [0.0, 0.0, 0.004],
    ]
    assert _rows(initial["R"]) == [[0.04, 0.008], [0.008, 0.06]]
    assert [float(v) for v in initial["prior_mean"]] == [0.0, 0.0, 0.2]
    assert _rows(initial["prior_cov"]) == [
        [1.0, 0.2, 0.0],
        [0.2, 1.0, 0.0],
        [0.0, 0.0, 0.5],
    ]
    assert "A" not in initial
    assert "goal_mean" not in initial and "control_gain" not in initial
    cs = extract_continuous_spec(spec)
    assert cs.n == 3 and cs.m == 2 and not cs.has_control
    assert cs.num_timesteps == NEW_EXEMPLAR_TIMESTEPS
    assert cs.dt == 0.1 and cs.random_seed == 43


def test_damped_oscillator_bias_jax_renders_and_runs(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_jax(_file_spec(), tmp_path / "damped_jax.py")
    assert ok, msg
    res = _run(Path(arts[0]), "GNN_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "jax", False, dims=3, timesteps=NEW_EXEMPLAR_TIMESTEPS)
    assert "jax_version" in res


def test_damped_oscillator_bias_numpyro_renders_and_runs_nuts(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_numpyro(_file_spec(), tmp_path / "damped_numpyro.py")
    assert ok, msg
    res = _run(Path(arts[0]), "NUMPYRO_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "numpyro", False, dims=3, timesteps=NEW_EXEMPLAR_TIMESTEPS)
    assert len(res["mcmc_posterior_means"]) == NEW_EXEMPLAR_TIMESTEPS
    # Independent chains and a larger draw budget qualify convergence across
    # supported JAX versions; numerical changes do not relax the R-hat gate.
    assert res["mcmc_sampling"] == {
        "num_warmup": 500,
        "num_samples": 1000,
        "num_chains": 2,
        "chain_method": "sequential",
    }
    assert res["mcmc_r_hat_max"] < 1.3
    assert res["validation"]["mcmc_finite"] is True


@pytest.mark.needs_torch
def test_damped_oscillator_bias_pytorch_renders(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_pytorch(_file_spec(), tmp_path / "damped_pytorch.py")
    assert ok, msg
    code = Path(arts[0]).read_text()
    assert "torch.distributions.MultivariateNormal" in code
    assert "GOAL_MEAN_RAW = None" in code
    res = _run(Path(arts[0]), "PYTORCH_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "pytorch", False, dims=3, timesteps=NEW_EXEMPLAR_TIMESTEPS)


@pytest.mark.needs_cmdstan
def test_damped_oscillator_bias_stan_program_and_driver(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_stan(_file_spec(), tmp_path / "damped_stan.py")
    assert ok, msg
    driver, program = Path(arts[0]), Path(arts[1])
    assert program.suffix == ".stan" and driver.suffix == ".py"
    text = program.read_text()
    assert "multi_normal_lpdf" in text and "obs_noise_scale" in text
    res = _run(driver, "STAN_OUTPUT_DIR", tmp_path / "out")
    _assert_schema(res, "stan", False, dims=3, timesteps=NEW_EXEMPLAR_TIMESTEPS)
    assert res["validation"]["rhat_ok"] is True


def test_ngclearn_continuous_renders_codegen_only(tmp_path: Path) -> None:
    """ngclearn renders without importing ngclearn (marker-gated to py3.12 and
    absent from the dev venv), so the script is compiled but not executed."""
    ok, msg, arts = render_gnn_to_ngclearn(_spec(True), tmp_path / "m_ngclearn.py")
    assert ok, msg
    script = Path(arts[0]).read_text()
    assert 'FRAMEWORK = "ngclearn"' in script
    assert "OUTPUT_ENV = 'NGCLEARN_OUTPUT_DIR'" in script
    assert "def kalman_step" in script
    py_compile.compile(arts[0], doraise=True)


def test_damped_oscillator_bias_ngclearn_renders_codegen_only(tmp_path: Path) -> None:
    ok, msg, arts = render_gnn_to_ngclearn(
        _file_spec(), tmp_path / "damped_ngclearn.py"
    )
    assert ok, msg
    py_compile.compile(arts[0], doraise=True)
    if importlib.util.find_spec("ngclearn") is not None:
        res = _run(Path(arts[0]), "NGCLEARN_OUTPUT_DIR", tmp_path / "out")
        assert res["circuit_vs_kalman_max_abs"] < 1e-9
        assert res["validation"]["all_valid"] is True


def test_discrete_regression_still_renders(tmp_path: Path) -> None:
    spec = {
        "name": "Disc",
        "model_name": "Disc",
        "initialparameterization": {
            "A": [[0.9, 0.1], [0.1, 0.9]],
            "B": [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]],
            "C": [0.0, 1.0],
            "D": [0.5, 0.5],
        },
        "model_parameters": {
            "num_hidden_states": 2,
            "num_obs": 2,
            "num_actions": 2,
            "num_timesteps": 3,
        },
    }
    assert not is_continuous_spec(spec)
    for fn, name in (
        (render_gnn_to_jax, "d_jax.py"),
        (render_gnn_to_numpyro, "d_numpyro.py"),
        (render_gnn_to_pytorch, "d_pytorch.py"),
        (render_gnn_to_stan, "d_stan.py"),
    ):
        ok, msg, _ = fn(spec, tmp_path / name)
        assert ok, f"{name}: {msg}"


def test_is_continuous_spec_fails_loud_on_malformed_spec() -> None:
    """BC-02c: unclassifiable specs raise instead of degrading to discrete."""
    malformed = {
        "name": "Broken",
        "model_name": "Broken",
        "initialparameterization": "not-a-mapping",
    }
    with pytest.raises(ValueError, match="initialparameterization must be a mapping"):
        is_continuous_spec(malformed)
