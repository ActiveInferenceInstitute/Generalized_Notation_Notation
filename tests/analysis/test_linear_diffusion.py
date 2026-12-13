"""Continuous-time inference compared with closed forms and joint conditioning."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gnn.analysis.linear_diffusion import LinearDiffusion, discretize_linear_diffusion
from gnn.extract.continuous_spec import extract_continuous_spec


def _model() -> LinearDiffusion:
    return LinearDiffusion(
        drift=[[0.0, 1.0], [0.0, 0.0]],
        spectral_density=[[0.0, 0.0], [0.0, 2.0]],
        H=[[1.0, 0.0], [1.0, -0.5]],
        R=[[0.5, 0.12], [0.12, 0.75]],
        prior_mean=[0.3, -0.4],
        prior_cov=[[1.0, 0.1], [0.1, 0.5]],
    )


def _acceleration(h: float) -> tuple[np.ndarray, np.ndarray]:
    return np.array([[1.0, h], [0.0, 1.0]]), np.array(
        [[2 * h**3 / 3, h**2], [h**2, 2 * h]]
    )


@pytest.mark.parametrize("h", [0.0, 1.0e-6, 0.25, 0.75, 2.0, 9.0])
def test_integrated_acceleration(h: float) -> None:
    F, Q = _model().transition(h)
    target_F, target_Q = _acceleration(h)
    assert_allclose(F, target_F, atol=1e-14)
    assert_allclose(Q, target_Q, rtol=2e-13)
    if h > 0:
        assert np.linalg.eigvalsh(Q).min() > 0


@pytest.mark.parametrize("rate", [0.0, 1e-9, 2.0, 1000.0])
def test_mean_reversion_including_long_gap(rate: float) -> None:
    F, Q = discretize_linear_diffusion([[-rate]], [[3.0]], 2.0)
    assert_allclose(F, [[math.exp(-2 * rate)]], atol=1e-14)
    expected = -math.expm1(-4 * rate) / (2 * rate) if rate else 2.0
    assert_allclose(Q, [[3 * expected]], rtol=1e-12)


def test_two_unequal_gaps_compose_noncommuting_covariance() -> None:
    M = [[-0.25, 3.0], [-1.0, -0.75]]
    W = [[0.4, -0.05], [-0.05, 0.08]]
    (A, B), (C, D), (F, Q) = [
        discretize_linear_diffusion(M, W, h) for h in (0.23, 0.61, 0.84)
    ]
    assert_allclose(F, C @ A, atol=1e-13)
    assert_allclose(Q, C @ B @ C.T + D, atol=1e-13)
    assert not np.allclose(Q, B + D)


def test_regular_conversion_requires_valid_gnn_covariance() -> None:
    spec = _model().regular_spec(0.25, 4)
    assert spec["model_kind"] == "continuous"
    parsed = extract_continuous_spec(spec)
    F, Q = _acceleration(0.25)
    assert_allclose(parsed.F, F)
    assert_allclose(parsed.Q, Q)
    assert (parsed.dt, parsed.num_timesteps) == (0.25, 4)
    model = LinearDiffusion([[0.0]], [[0.0]], [[1.0]], [[1.0]], [0.0], [[1.0]])
    assert_allclose(model.transition(1.0)[1], [[0.0]])
    with pytest.raises(ValueError, match="positive definite"):
        model.regular_spec(1.0, 2)


def test_irregular_inference_matches_dense_conditioning() -> None:
    """Build the entire joint Gaussian directly, without a filtering recursion."""
    model = _model()
    times = np.array([2.0, 2.25, 2.6, 3.0])
    y = np.array([[0.8, -0.1], [0.2, 0.5], [0.0, 0.0], [0.25, -0.2]])
    mask = np.array([[True, True], [False, True], [False, False], [True, False]])
    run = model.infer(times, y, observed=mask)
    means = np.concatenate(
        [_acceleration(t - times[0])[0] @ model.prior_mean for t in times]
    )

    def cross(t: float, s: float) -> np.ndarray:
        if t > s:
            return cross(s, t).T
        F, Q = _acceleration(t - times[0])
        return (F @ model.prior_cov @ F.T + Q) @ _acceleration(s - t)[0].T

    cov = np.block([[cross(t, s) for s in times] for t in times])
    H = np.kron(np.eye(4), model.H)
    S = H @ cov @ H.T + np.kron(np.eye(4), model.R)
    residual = y.ravel() - H @ means

    def conditional(index: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        chosen = np.flatnonzero(mask[:last].ravel())
        block = slice(2 * index, 2 * index + 2)
        joint = cov[block] @ H[chosen].T
        gain = np.linalg.solve(S[np.ix_(chosen, chosen)], joint.T).T
        return means[block] + gain @ residual[chosen], cov[
            block, block
        ] - gain @ joint.T

    for i in range(len(times)):
        for horizon, mu, P in [
            (i + 1, run.filtered_mean, run.filtered_cov),
            (4, run.smoothed_mean, run.smoothed_cov),
        ]:
            m, V = conditional(i, horizon)
            assert_allclose(mu[i], m, atol=3e-13)
            assert_allclose(P[i], V, atol=3e-13)
    obs = mask.ravel()
    v = residual[obs]
    U = S[np.ix_(obs, obs)]
    score = -0.5 * (
        v.size * np.log(2 * np.pi) + np.linalg.slogdet(U)[1] + v @ np.linalg.solve(U, v)
    )
    assert run.log_evidence == pytest.approx(score, abs=1e-12)
    assert_allclose(run.filtered_mean[2], _acceleration(0.35)[0] @ run.filtered_mean[1])
    assert not np.allclose(run.smoothed_mean[2], run.filtered_mean[2])


def test_masked_measurements_and_single_epoch() -> None:
    m = _model()
    trace = m.infer([4.0], [[10.0, -8.0]], observed=[[False, False]])
    assert trace.log_evidence == 0.0
    assert_allclose(trace.filtered_mean[0], m.prior_mean)
    assert_allclose(trace.smoothed_cov[0], m.prior_cov)
    assert_allclose(
        m.infer([1.0, 2.0], [[1.0, 0.0], [0.0, 3.0]]).filtered_mean,
        m.infer([7.0, 8.0], [[1.0, 0.0], [0.0, 3.0]]).filtered_mean,
    )


@pytest.mark.parametrize(
    "t,y,mask",
    [
        ([], [], None),
        ([0.0, 0.0], [[1.0, 0.0], [2.0, 3.0]], None),
        ([1.0, 0.0], [[1.0, 0.0], [2.0, 3.0]], None),
        ([0.0, float("nan")], [[1.0, 0.0], [2.0, 3.0]], None),
        ([1.0], [[0.0]], None),
        ([1.0], [[1.0, 2.0]], [[1, 0]]),
        ([1.0], [[1.0, 2.0]], [[True]]),
        ([1.0], [[1.0, float("inf")]], None),
    ],
)
def test_invalid_observation_protocol(
    t: list[float], y: list[list[float]], mask: object
) -> None:
    with pytest.raises(ValueError):
        _model().infer(t, y, observed=mask)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "M,W,h",
    [
        ([[1.0]], [[1.0]], -1),
        ([[1.0]], [[1.0]], float("nan")),
        ([[1.0]], [[1.0]], True),
        ([[1.0]], [[1.0]], float("inf")),
        ([[0.0]], [[-1.0]], 1),
        ([[1.0, 2.0]], [[1.0]], 1),
        ([[1.0]], [[1.0, 2.0]], 1),
        (np.eye(2), [[1.0, 0.1], [0.0, 1.0]], 1),
        ([[1j]], [[1.0]], 1),
        ([[1.0]], [[float("nan")]], 1),
    ],
)
def test_invalid_dynamics(M: object, W: object, h: object) -> None:
    with pytest.raises(ValueError):
        discretize_linear_diffusion(M, W, h)  # type: ignore[arg-type]


def test_missing_middle_reading_has_closed_form_smoothing_update() -> None:
    """The article's fraction is a scalar conditional expectation."""
    model = LinearDiffusion(
        [[0.0, 1.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 2.0]],
        [[1.0, 0.0]],
        [[0.25]],
        [0.0, 0.0],
        np.eye(2),
    )
    result = model.infer(
        [0.0, 0.25, 1.0], [[0.0], [0.0], [1.0]], observed=[[True], [False], [True]]
    )
    assert_allclose(result.filtered_mean[:, 0], [0.0, 0.0, 112 / 127])
    assert_allclose(result.smoothed_mean[:, 0], [12 / 127, 487 / 2032, 112 / 127])
    assert_allclose(result.filtered_cov[1, 0, 0], 1 / 5 + 1 / 16 + 1 / 96)
    assert_allclose(
        result.smoothed_cov[1, 0, 0],
        1 / 5 + 1 / 16 + 1 / 96 - (487 / 960) ** 2 / (127 / 60),
    )
    # Dropping a fully unobserved epoch must preserve the endpoint law.
    reduced = model.infer([0.0, 1.0], [[0.0], [1.0]])
    assert_allclose(result.smoothed_cov[[0, 2]], reduced.smoothed_cov)
    assert result.log_evidence == pytest.approx(reduced.log_evidence)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("prior_mean", [1.0]),
        ("prior_cov", [[0.0, 0.0], [0.0, 1.0]]),
        ("H", [[1.0]]),
        ("R", [[1.0, 0.0], [0.0, -1.0]]),
    ],
)
def test_model_requires_compatible_prior_and_sensor(key: str, bad: object) -> None:
    args = dict(vars(_model()))
    args[key] = bad
    with pytest.raises(ValueError):
        LinearDiffusion(**args)


def test_caller_changes_cannot_modify_checked_data() -> None:
    H = np.array([[1.0, 0.0], [1.0, -0.5]])
    args = dict(vars(_model()))
    args["H"] = H
    model = LinearDiffusion(**args)
    H[:] = 0.0
    assert model.H[0, 0] == 1.0
    with pytest.raises(ValueError):
        model.H[0, 0] = 0.0


def test_regular_parameters_are_serializable() -> None:
    import json

    spec = _model().regular_spec(np.float64(0.1), np.int64(3))
    assert extract_continuous_spec(json.loads(json.dumps(spec))).num_timesteps == 3
