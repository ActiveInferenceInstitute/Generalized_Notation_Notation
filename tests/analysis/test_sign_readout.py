"""Score the two observation policies independently from their joint tables."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from gnn.analysis.clocked_detector import (
    ClockedDetector,
    Forecast,
    compare_sign_readouts,
)
from gnn.extract import extract_to_json


def _direct(mass, wired, beta):
    # Columns are silence and alarm. Rows are negative and positive sign.
    a, b, c, d = mass
    joint = np.array([[c + d, 0], [0, a + b] if wired else [b, a]])
    prior = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    mask = joint > 0
    information = sum(joint[mask] * np.log(joint[mask] / prior[mask]))
    preference = joint.sum(axis=0) @ np.log(
        [1 / (1 + math.exp(beta)), 1 / (1 + math.exp(-beta))]
    )
    return -information - preference


@pytest.mark.parametrize("beta", [-2.0, 0.0, math.log(2), 3.0])
def test_log_odds_equal_expected_free_energy_difference_less_prior_penalty(beta):
    for mass in np.random.default_rng(32).dirichlet([0.3, 0.7, 0.9, 0.2], size=40):
        result = compare_sign_readouts(Forecast(1.0, tuple(mass)), cost=0.5)
        delta = _direct(mass, False, beta) - _direct(mass, True, beta)
        assert result.log_odds(beta) == pytest.approx(delta - 0.5, abs=2e-14)
        assert result.log_odds(result.threshold) == pytest.approx(0, abs=2e-14)


def test_two_models_reverse_the_decision_under_double_alarm_odds():
    model = ClockedDetector(math.log(2), math.log(2), 2 / 3)
    a, b = (
        model.forecast((0, 1, 3), ("alarm", "silence"), law=law)
        for law in ("exact", "sign_chain")
    )
    exact, reduced = (compare_sign_readouts(f, cost=0.5) for f in (a, b))
    assert a.evidence == pytest.approx(b.evidence)
    assert exact.threshold < math.log(2) < reduced.threshold
    assert exact.log_odds(math.log(2)) > 0 > reduced.log_odds(math.log(2))


def test_link_never_misses_a_positive():
    for cost in (0.0, 0.2):
        result = compare_sign_readouts(Forecast(1, (0.5, 0, 0.25, 0.25)), cost=cost)
        assert result.threshold is None
        assert result.log_odds(9999) == -cost


def test_certain_sign_and_rare_outage():
    certain = compare_sign_readouts(Forecast(1, (0.5, 0.5, 0, 0)), cost=0.25)
    assert certain.information_gain == 0
    assert certain.threshold == 0.5
    rare = compare_sign_readouts(Forecast(1, (0, 1e-320, 1, 0)), cost=0)
    assert 0 < rare.information_gain < 1e-316
    assert math.isfinite(rare.threshold)


@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "1.0"])
def test_readout_rejects_invalid_inputs(bad):
    forecast = Forecast(1, (0.25,) * 4)
    with pytest.raises(ValueError):
        compare_sign_readouts(forecast, cost=bad)
    with pytest.raises(ValueError):
        compare_sign_readouts(forecast, cost=0.5).log_odds(bad)


@pytest.mark.parametrize(
    "mass", [(1, 1, 0, 0), (0.1, -0.1, 0, 1), (math.nan, 0, 0.1, 0.9)]
)
def test_forecast_must_be_a_distribution(mass):
    with pytest.raises(ValueError):
        compare_sign_readouts(Forecast(1, mass), cost=0)


def test_negative_penalty_is_not_a_cost():
    with pytest.raises(ValueError, match="nonnegative"):
        compare_sign_readouts(Forecast(1, (0.25,) * 4), cost=-1)


def test_explicit_finite_gnn_projection_selects_the_same_readout():
    source = (
        Path(__file__).resolve().parents[2] / "docs/gnn/advanced/clocked_projection.md"
    )
    payload = json.loads(
        extract_to_json(
            source, strict_validation=True, strict_probabilities=True, on_error="raise"
        )
    )
    # The second likelihood row is an alarm followed by silence.
    mass = np.array(payload["A_matrix"][1]) * payload["D_vector"]
    assert mass.sum() == pytest.approx(4 / 27)
    mass /= mass.sum()
    direct = _direct(mass, False, math.log(2)) - _direct(mass, True, math.log(2)) - 0.5
    model = ClockedDetector(math.log(2), math.log(2), 2 / 3)
    score = compare_sign_readouts(
        model.forecast((0, 1, 3), ("alarm", "silence")), cost=0.5
    )
    assert direct > 0
    assert direct == pytest.approx(score.log_odds(math.log(2)), abs=1e-14)
