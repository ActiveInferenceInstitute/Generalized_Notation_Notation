"""Threshold measurements compared with direct integration over state and noise."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import ndtr, roots_legendre

from gnn.analysis.threshold_sensor import compare_sign_plans, threshold_update


def test_silence_alarm_and_no_attempt() -> None:
    """Reproduce the three analytical examples with unit state and noise variance."""
    base = 1 / math.sqrt(math.pi)
    for event, mean in [("silent", -base), ("alarm", base), ("unscheduled", 0.0)]:
        result = threshold_update(0, 1, 1, 0, event=event)
        assert result.mean == pytest.approx(mean)
        assert result.variance == pytest.approx(1 - mean**2)
        assert result.log_evidence == pytest.approx(
            0 if event == "unscheduled" else -math.log(2)
        )
    lost = threshold_update(0, 1, 1, 0, event="silent", loss=1 / 3)
    assert lost.mean == pytest.approx(-base / 2)
    assert lost.variance == pytest.approx(1 - 1 / (4 * math.pi))
    assert lost.log_evidence == pytest.approx(math.log(2 / 3))


@pytest.mark.parametrize(
    "m,s,r,t", [(0.0, 1.0, 1.0, 0.0), (1.4, 0.55, 2.0, -0.3), (-0.8, 1.8, 0.2, 1.1)]
)
@pytest.mark.parametrize("loss", [0.0, 0.2, 0.95])
@pytest.mark.parametrize("event", ["alarm", "silent"])
def test_continuous_likelihood_integration(
    m: float, s: float, r: float, t: float, loss: float, event: Any
) -> None:
    # Integrate the state density times the conditional event probability.
    def kernel(z: float, k: int) -> float:
        x = m + s * z
        alarm = (1 - loss) * ndtr((x - t) / r)
        p = alarm if event == "alarm" else 1 - alarm
        return float(p * x**k * math.exp(-(z**2) / 2) / math.sqrt(2 * math.pi))

    p, a, b = (
        quad(kernel, -12, 12, args=(i,), epsabs=2e-14, epsrel=1e-13)[0]
        for i in range(3)
    )
    result = threshold_update(m, s, r, t, event=event, loss=loss)
    assert_allclose(
        [result.log_evidence, result.mean, result.variance],
        [math.log(p), a / p, b / p - (a / p) ** 2],
        rtol=2e-12,
        atol=2e-13,
    )


@pytest.mark.parametrize("loss", [0.0, 0.01, 0.5, 0.999999999])
def test_total_expectation_and_variance(loss: float) -> None:
    a = threshold_update(1.5, 2, 1, -0.3, event="alarm", loss=loss)
    b = threshold_update(1.5, 2, 1, -0.3, event="silent", loss=loss)
    p, q = math.exp(a.log_evidence), math.exp(b.log_evidence)
    assert_allclose(
        [
            p + q,
            p * a.mean + q * b.mean,
            p * (a.variance + a.mean**2) + q * (b.variance + b.mean**2),
        ],
        [1, 1.5, 6.25],
    )


@pytest.mark.parametrize("z", [6.0, 8.0, 9.0, 40.0, 100.0])
def test_rare_alarm_remains_informative(z: float) -> None:
    # Directly integrate the overshoot on its natural 1/z scale. A raw
    # Gaussian density would underflow for z = 40 and z = 100.
    def integrand(u: float, k: int) -> float:
        return u**k * math.exp(-u - (u / z) ** 2 / 2)

    p, a, b = (
        quad(integrand, 0, math.inf, args=(k,), epsabs=2e-13, epsrel=2e-13)[0]
        for k in range(3)
    )
    noise = 1e-5
    s = math.hypot(1, noise)
    r = threshold_update(0, 1, noise, s * z, event="alarm")
    assert r.log_evidence == pytest.approx(
        math.log(p / z) - z * z / 2 - math.log(2 * math.pi) / 2, abs=1e-11
    )
    assert r.mean == pytest.approx((z + a / p / z) / s, abs=1e-12)
    assert r.variance == pytest.approx(
        (noise**2 + (b / p - (a / p) ** 2) / z**2) / s**2, rel=1e-10
    )


def test_no_possible_alarm() -> None:
    r = threshold_update(1, 2, 3, 4, event="silent", loss=1)
    assert (r.mean, r.variance, r.log_evidence) == (1, 4, 0)
    with pytest.raises(ValueError, match="impossible"):
        threshold_update(1, 2, 3, 4, event="alarm", loss=1)


@pytest.mark.parametrize(
    "changes",
    [
        {"mean": math.nan},
        {"state_sd": 0},
        {"noise_sd": -1},
        {"state_sd": True},
        {"threshold": math.inf},
        {"event": "missing"},
        {"loss": -1e-9},
        {"loss": 1.1},
        {"noise_sd": "3"},
        {"state_sd": 1e200},
    ],
)
def test_invalid_event_inputs(changes: dict[str, Any]) -> None:
    args: dict[str, Any] = dict(
        mean=0, state_sd=1, noise_sd=1, threshold=0, event="silent"
    )
    with pytest.raises(ValueError):
        threshold_update(**(args | changes))


def _quadrature(x: float, y: float, rho: float) -> np.ndarray:
    # Independent of the angle formula. Given a positive state, integrate
    # both noise variables. Only the last Gaussian CDF is analytic.
    z, w = roots_legendre(160)
    state = 6 * (z + 1)
    weights = 12 * w * np.exp(-(state**2) / 2) / math.sqrt(2 * math.pi)
    lo = np.maximum(-12, -state / x)[:, None]
    a = (12 + lo) / 2 + (12 - lo) * z / 2
    b = ndtr((state[:, None] / y + rho * a) / math.sqrt(1 - rho * rho))
    both = float(
        weights
        @ (((12 - lo) / 2 * np.exp(-a * a / 2) * b / math.sqrt(2 * math.pi)) @ w)
    )
    first = float(weights @ ndtr(state / x))
    second = float(weights @ ndtr(state / y))
    return np.array([both, first - both, second - both, 1 - first - second + both])


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.75, 0.95])
@pytest.mark.parametrize("noise", [(1 / math.sqrt(3), 1.0), (0.35, 1.75)])
def test_correlated_pair_against_quadrature(
    noise: tuple[float, float], rho: float
) -> None:
    result = compare_sign_plans(
        noise, repeat_correlation=rho, prior=(0.05, 0.4, 0.25, 0.3), precision=1.0
    )
    for k, plan in enumerate(result.plans):
        i, j = divmod(k, 2)
        a = _quadrature(noise[i], noise[j], rho if i == j else 0)
        assert_allclose(plan.given_positive, a, atol=1e-12, rtol=0)
        marginal = (a + a[::-1]) / 2
        info = float(a @ np.log(a / marginal))
        assert plan.information == pytest.approx(info, abs=1e-12)
        assert plan.cost == pytest.approx(math.log(4) - info, abs=1e-12)


def test_repeat_noise_reverses_order_and_plan_mode_differs_from_first_move() -> None:
    noise = (1 / math.sqrt(3), 1.0)
    args = dict(prior=(0.05, 0.4, 0.25, 0.3), precision=1.0)
    independent = compare_sign_plans(noise, repeat_correlation=0, **args)
    correlated = compare_sign_plans(noise, repeat_correlation=0.75, **args)
    assert independent.plans[0].cost < independent.plans[1].cost
    assert correlated.plans[0].cost > correlated.plans[1].cost
    assert correlated.plans[1].cost == correlated.plans[2].cost
    assert correlated.probabilities.index(max(correlated.probabilities)) == 1
    assert correlated.first_action[1] > 0.5
    assert_allclose(
        correlated.first_action, [0.4670381793583717, 0.5329618206416283], atol=1e-14
    )
    # Treating the two reports as independent sources of information about
    # the sign would prefer AA, whatever the repeat correlation.
    assert correlated.plans[0].single_sum > correlated.plans[1].single_sum


def test_fully_shared_noise_and_zero_support() -> None:
    r = compare_sign_plans(
        (1.0, 2.0),
        repeat_correlation=1.0,
        precision=1e100,
        prior=(0.0, 0.25, 0.75, 0.0),
    )
    assert r.plans[0].given_positive == (0.75, 0.0, 0.0, 0.25)
    assert r.plans[0].single_sum == pytest.approx(2 * r.plans[0].information)
    assert_allclose(r.first_action, [0.25, 0.75])
    assert r.probabilities[0] == r.probabilities[-1] == 0
    zero = compare_sign_plans(
        (0.1, 1.0), repeat_correlation=0.5, precision=0, prior=(0.3, 0.3, 0.4, 0.0)
    )
    assert_allclose(zero.probabilities, [0.3, 0.3, 0.4, 0])


@pytest.mark.parametrize(
    "args",
    [
        {"noise": (1.0,)},
        {"noise": (1.0, 0.0)},
        {"noise": (1.0, math.nan)},
        {"repeat_correlation": -1},
        {"repeat_correlation": 1.1},
        {"prior": (0.5, 0.5)},
        {"prior": (0.1, 0.1, 0.2, 0.1)},
        {"prior": (1.0, -0.1, 0.1, 0.0)},
        {"precision": -1},
        {"precision": math.inf},
    ],
)
def test_invalid_plans(args: dict[str, Any]) -> None:
    defaults: dict[str, Any] = dict(
        noise=(1.0, 2.0), repeat_correlation=0.2, prior=(0.25,) * 4, precision=1.0
    )
    with pytest.raises(ValueError):
        compare_sign_plans(**(defaults | args))


def test_alarm_with_far_negative_forecast_keeps_overshoot() -> None:
    # Standardized threshold ~1e10. Subtracting the exceptional shift
    # from the prior mean would erase the still-positive overshoot.
    r = threshold_update(-1e10, 1.0, 1e-15, 0.0, event="alarm")
    assert r.mean == pytest.approx(1e-10, rel=1e-8, abs=1e-18)
    assert r.variance == pytest.approx(1e-20, rel=1e-8, abs=1e-28)


def test_mixed_plan_crossing_and_endpoints() -> None:
    def gains(rho: float) -> tuple[float, float]:
        plans = compare_sign_plans(
            (1 / math.sqrt(3), 1.0),
            repeat_correlation=rho,
            prior=(0.05, 0.4, 0.25, 0.3),
            precision=1.0,
        ).plans
        return plans[0].information, plans[1].information

    rows = [gains(i / 100) for i in range(101)]
    assert rows[0][0] == pytest.approx(0.3442856968574739, abs=1e-14)
    assert rows[-1][0] == pytest.approx(0.24258597169364055, abs=1e-14)
    assert all(
        b[0] < a[0] and b[1] == a[1] for a, b in zip(rows[:-1], rows[1:], strict=True)
    )
    lo, mix = gains(0.6528357019)
    hi, _ = gains(0.6528357020)
    assert hi < mix < lo
