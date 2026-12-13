"""Threshold inference and sign experiments with dependent measurements.

The Gaussian forecast and joint sensor law are explicit inputs. These
calculations leave diffusion masks unchanged. See the two derivations
in docs/gnn/advanced/threshold_observations.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Literal


@dataclass(frozen=True)
class EventMoments:
    """Posterior moments and log probability of the recorded event."""

    mean: float
    variance: float
    log_evidence: float


def _number(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} must be a finite real number")
    return float(value)


def _positive(value: float, label: str) -> float:
    x = _number(value, label)
    if x <= 0:
        raise ValueError(f"{label} must be positive")
    return x


def _upper_tail(a: float) -> tuple[float, float, float]:
    """Log mass, mean offset and variance above a. For a>6 center at a."""
    if a > 6:
        # In the rare tail, lambda = phi(a)/Phi(-a) = a + q_1,
        # q_i = i/(a + q_{i+1}). Differentiate this continued fraction
        # for Var = 1 - lambda' = -q_1'. Avoid two nearly equal squares.
        q = derivative = 0.0
        for i in range(64, 0, -1):
            denominator = a + q
            q = i / denominator
            derivative = -q * (1 + derivative) / denominator
        ratio = a + q
        return (
            -0.5 * a * a - math.log(math.sqrt(2 * math.pi)) - math.log(ratio),
            q,
            -derivative,
        )
    if a < 0:
        log_p = math.log1p(-0.5 * math.erfc(-a / math.sqrt(2)))
    else:
        log_p = math.log(0.5 * math.erfc(a / math.sqrt(2)))
    ratio = math.exp(-0.5 * a * a - log_p) / math.sqrt(2 * math.pi)
    return log_p, ratio, 1 - ratio * (ratio - a)


def threshold_update(
    mean: float,
    state_sd: float,
    noise_sd: float,
    threshold: float,
    *,
    event: Literal["alarm", "silent", "unscheduled"],
    loss: float = 0.0,
) -> EventMoments:
    """Condition X on a one-bit record of X plus independent normal noise.

    A working sensor sends an alarm precisely above threshold. At scheduled
    attempts the observation channel fails with probability ``loss``, independently
    of state and noise. A silent receiver cannot tell a failed channel from a
    below-threshold measurement. An unscheduled attempt is externally omitted.
    The conditioned density generally ceases to be Gaussian after one attempt.
    """
    m = _number(mean, "mean")
    s = _positive(state_sd, "state_sd")
    r = _positive(noise_sd, "noise_sd")
    t = _number(threshold, "threshold")
    p = _number(loss, "loss")
    if event not in ("alarm", "silent", "unscheduled") or not 0 <= p <= 1:
        raise ValueError("Supply a known event and a loss probability in [0, 1]")
    prior_var = _positive(s * s, "state variance")
    if event == "unscheduled" or (event == "silent" and p == 1):
        return EventMoments(m, prior_var, 0.0)
    if p == 1:
        raise ValueError("an alarm is impossible with complete loss")
    scale = math.hypot(s, r)
    sign = 1 if event == "alarm" else -1
    a = _number(sign * (t - m) / scale, "standardized threshold")
    log_tail, offset, tail_var = _upper_tail(a)
    log_working = math.log1p(-p) + log_tail
    # Regress the state on the analogue value. Only the first component
    # changes under selection. The independent residual keeps its variance.
    delta = sign * s * (s / scale) * offset
    if a > 6:
        # Center at the threshold to avoid cancellation with a distant
        # prior mean. The remaining overshoot is of order 1/a.
        selected_mean = math.fsum([m * (r / scale) ** 2, t * (s / scale) ** 2, delta])
    else:
        selected_mean = m + delta
    var = prior_var * ((r / scale) ** 2 + (s / scale) ** 2 * tail_var)
    if event == "silent" and p:
        # Mix with the forecast on channel failure. Keep the contribution
        # of distinct component means to the posterior variance.
        log_loss = math.log(p)
        high = max(log_loss, log_working)
        log_p = high + math.log1p(math.exp(min(log_loss, log_working) - high))
        w = math.exp(log_working - log_p)
        u = math.exp(log_loss - log_p)
        shift = selected_mean - m
        var = w * var + u * prior_var + w * u * shift * shift
        selected_mean = w * selected_mean + u * m
        if a < 0:
            log_p = math.log1p((1 - p) * math.expm1(log_tail))
    else:
        log_p = log_working
    return EventMoments(
        _number(selected_mean, "posterior mean"),
        _positive(var, "posterior variance"),
        min(0.0, _number(log_p, "log evidence")),
    )


@dataclass(frozen=True)
class SignPlan:
    """Report probabilities (++,+-,-+,--) given X>0, and scores in nats."""

    given_positive: tuple[float, float, float, float]
    information: float
    single_sum: float
    cost: float


@dataclass(frozen=True)
class SignComparison:
    """Rows follow AA, AB, BA, BB. First-action masses follow A, B."""

    plans: tuple[SignPlan, ...]
    probabilities: tuple[float, ...]
    first_action: tuple[float, float]


def _information(a: float, b: float) -> float:
    """Mass-weighted KL from (a,b)/(a+b) to a fair bit."""
    mass = a + b
    if not mass:
        return 0.0
    z = abs(a - b) / mass
    if z < 1e-3:
        return mass * z * z * (0.5 + z * z * (1 / 12 + z * z / 30))
    return math.fsum(v * math.log(2 * v / mass) for v in (a, b) if v)


def _sign_pair(x: float, y: float, correlation: float) -> SignPlan:
    error_x = math.atan(x) / math.pi
    error_y = math.atan(y) / math.pi
    if x == y:
        # Half-angle formula stays accurate at perfect repeats.
        b = x / math.hypot(1, x)
        d = 2 * math.asin(b * math.sqrt((1 - correlation) / 2)) / math.pi
    else:
        # Distinct sensors have independent errors. The numerator is
        # sqrt((1+x^2)(1+y^2)-1), evaluated without cancellation.
        d = math.atan2(math.hypot(x, y, x * y), 1) / math.pi
    # Known individual sign errors and disagreement fix the four cells.
    pp = 1 - (error_x + error_y + d) / 2
    pm = ((error_y - error_x) + d) / 2
    mp = ((error_x - error_y) + d) / 2
    mm = (error_x + error_y - d) / 2
    row = (pp, pm, mp, mm)
    if min(row) < 0:
        raise ValueError("sign probabilities exceed floating-point resolution")
    # Conditional on the opposite sign of X, both observation signs flip.
    gain = _information(pp, mm) + _information(pm, mp)
    single_sum = _information(error_x, 1 - error_x) + _information(error_y, 1 - error_y)
    return SignPlan(row, gain, single_sum, math.log(4) - gain)


def compare_sign_plans(
    noise: tuple[float, float],
    *,
    repeat_correlation: float,
    prior: tuple[float, float, float, float],
    precision: float,
) -> SignComparison:
    """Compare fixed two-sensor plans for learning the sign of X ~ N(0,1).

    Each report is the sign of X plus independent-of-X Gaussian noise.
    Positive noise standard deviations follow A,B. The same instrument
    can share errors across attempts. Distinct instruments have independent
    noise. Use the uniform preference over sign pairs and a normalized
    four-plan prior. This fixed-plan calculation does not branch on a report.
    """
    if len(noise) != 2 or len(prior) != 4:
        raise ValueError("supply two noise scales and four prior masses")
    x, y = (_positive(t, "noise") for t in noise)
    rho = _number(repeat_correlation, "repeat correlation")
    gamma = _number(precision, "precision")
    if not 0 <= rho <= 1 or gamma < 0:
        raise ValueError(
            "repeat correlation must be in [0, 1] and precision nonnegative"
        )
    h = tuple(_number(t, "prior") for t in prior)
    if not all(0 <= p <= 1 for p in h) or abs(math.fsum(h) - 1) > 1e-12:
        raise ValueError("prior must be a probability law")
    ab = _sign_pair(x, y, 0.0)
    pp, pm, mp, mm = ab.given_positive
    ba = SignPlan((pp, mp, pm, mm), ab.information, ab.single_sum, ab.cost)
    plans = (_sign_pair(x, x, rho), ab, ba, _sign_pair(y, y, rho))
    best = max(plan.information for plan, p in zip(plans, h, strict=True) if p)
    weights = tuple(
        p * math.exp(gamma * (plan.information - best)) if p else 0.0
        for plan, p in zip(plans, h, strict=True)
    )
    total = math.fsum(weights)
    probabilities = tuple(w / total for w in weights)
    return SignComparison(
        plans,
        probabilities,
        (math.fsum(probabilities[:2]), math.fsum(probabilities[2:])),
    )
