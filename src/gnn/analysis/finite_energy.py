"""Strict finite costs in nats for a single state factor and observation channel.

A[observation, state] and B[next_state, state, action] are column stochastic.
All inputs are checked, including unused actions. Zero-mass terms contribute
zero. Requests for impossible observations or infinite costs raise ValueError.
"""

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Vector = NDArray[np.float64]


def _array(name: str, values: ArrayLike, ndim: int) -> _Vector:
    raw = np.asarray(values, dtype=object)
    if raw.ndim != ndim or not raw.size:
        raise ValueError(f"{name} must be nonempty with rank {ndim}")
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in raw.flat):
        raise ValueError(f"{name} must contain real numbers")
    try:
        a = raw.astype(np.float64)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float64 range") from exc
    if any(value != 0 for value in raw[a == 0]):
        raise ValueError(f"{name} underflow lost nonzero input")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _law(name: str, values: ArrayLike, ndim: int = 1, axis: int = 0) -> _Vector:
    a = _array(name, values, ndim)
    if np.any((a < 0) | (a > 1)) or not np.allclose(
        a.sum(axis=axis), 1, rtol=0, atol=1e-12
    ):
        raise ValueError(f"{name} must be probabilities summing to one on axis {axis}")
    return a


def _index(name: str, value: int, size: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not 0 <= value < size
    ):
        raise ValueError(f"{name} must be a zero-based index below {size}")
    return int(value)


def _kl(q: _Vector, p: _Vector) -> float:
    use = q > 0
    if np.any(p[use] == 0):
        raise ValueError("positive mass outside reference support")
    return float(q[use] @ (np.log(q[use]) - np.log(p[use])))


def observed_vfe(
    observation: int, trial: ArrayLike, prior: ArrayLike, likelihood: ArrayLike
) -> float:
    """Return KL(trial || prior) minus expected log likelihood of one observed index."""
    q = _law("trial", trial)
    p = _law("prior", prior)
    a = _law("likelihood", likelihood, 2)
    if p.shape != q.shape or a.shape[1] != q.size:
        raise ValueError("inconsistent state axes")
    row = a[_index("observation", observation, a.shape[0])]
    if not np.any((row > 0) & (p > 0)):
        raise ValueError("impossible observation under prior")
    use = q > 0
    if np.any(row[use] == 0):
        raise ValueError("trial outside observation support")
    return _kl(q, p) - float(q[use] @ np.log(row[use]))


def _model(
    q: _Vector, likelihood: ArrayLike, transition: ArrayLike
) -> tuple[_Vector, _Vector]:
    a = _law("likelihood", likelihood, 2)
    b = _law("transition", transition, 3)
    if a.shape[1] != q.size or b.shape[:2] != (q.size, q.size):
        raise ValueError("expected A[observation,state] and B[next,state,action]")
    return a, b


def _log_preferences(
    n: int, probabilities: ArrayLike | None, logits: ArrayLike | None
) -> _Vector:
    if probabilities is not None and logits is None:
        c = _law("preferences", probabilities)
        log_c = np.full(c.shape, -np.inf)
        np.log(c, out=log_c, where=c > 0)
    elif probabilities is None and logits is not None:
        x = _array("preference_logits", logits, 1)
        with np.errstate(over="ignore", under="ignore"):
            x = x - x.max()
            log_c = x - math.log(float(np.exp(x).sum()))
        if not np.isfinite(log_c).all():
            raise ValueError("logit range exceeds float64")
    else:
        raise ValueError("supply exactly one of preferences and preference_logits")
    if log_c.size != n:
        raise ValueError("one preference per observation required")
    return log_c


def _predict(matrix: _Vector, belief: _Vector) -> _Vector:
    result = matrix @ belief
    if np.any((result == 0) & np.any(matrix[:, belief > 0] > 0, axis=1)):
        raise ValueError("prediction underflow lost positive support")
    return result


@dataclass(frozen=True, slots=True)
class EFEComponents:
    """One-step costs in nats. Subtract information from preference surprisal."""

    risk: float
    ambiguity: float
    preference_surprisal: float
    mutual_information: float

    @property
    def total(self) -> float:
        """Return risk plus ambiguity, in the scalar evaluator's operation order."""
        return self.risk + self.ambiguity


def _efe(a: _Vector, r: _Vector, log_c: _Vector) -> EFEComponents:
    y = _predict(a, r)
    use = y > 0
    if not np.isfinite(log_c[use]).all():
        raise ValueError("predicted observations outside preference support")
    risk = y[use] @ (np.log(y[use]) - log_c[use])
    log_a = np.zeros_like(a)
    np.log(a, out=log_a, where=a > 0)
    ambiguity = -(a * log_a).sum(axis=0) @ r
    result = float(risk + ambiguity)
    if not math.isfinite(result):
        raise ValueError("expected cost exceeds float64 range")
    # Compute information directly under the joint law. A row outside
    # predictive support can still be positive in an unreachable state.
    log_y = np.zeros_like(y)
    np.log(y, out=log_y, where=use)
    info = (a * (log_a - log_y[:, None])).sum(axis=0) @ r
    surprisal = -float(y[use] @ log_c[use])
    if not math.isfinite(surprisal):
        raise ValueError("preference surprisal exceeds float64 range")
    return EFEComponents(float(risk), float(ambiguity), surprisal, float(info))


def one_step_efe_components(
    belief: ArrayLike,
    likelihood: ArrayLike,
    transition: ArrayLike,
    action: int,
    *,
    preferences: ArrayLike | None = None,
    preference_logits: ArrayLike | None = None,
) -> EFEComponents:
    """Decompose one action under the predicted joint law, in nats.

    Risk is KL(predicted observations || preferences). Ambiguity is
    mean channel entropy. Preference surprisal is cross-entropy against
    preferences. Information is the mean KL of a channel column against
    the predicted observation law. Both averages use the next-state law.
    """
    q = _law("belief", belief)
    a, b = _model(q, likelihood, transition)
    u = _index("action", action, b.shape[2])
    return _efe(
        a,
        _predict(b[:, :, u], q),
        _log_preferences(a.shape[0], preferences, preference_logits),
    )


def one_step_efe(
    belief: ArrayLike,
    likelihood: ArrayLike,
    transition: ArrayLike,
    action: int,
    *,
    preferences: ArrayLike | None = None,
    preference_logits: ArrayLike | None = None,
) -> float:
    """Predict once under action and return risk plus expected channel entropy.

    Supply normalized observation preferences or finite logits. Lower is better.
    """
    return one_step_efe_components(
        belief,
        likelihood,
        transition,
        action,
        preferences=preferences,
        preference_logits=preference_logits,
    ).total


def generalized_free_energy(
    observation: int,
    trial: ArrayLike,
    prior: ArrayLike,
    likelihood: ArrayLike,
    transition: ArrayLike,
    *,
    policy_weights: ArrayLike,
    policy_prior: ArrayLike,
    future_beliefs: ArrayLike,
    preferences: ArrayLike | None = None,
    preference_logits: ArrayLike | None = None,
) -> float:
    """Finite one-action policies sharing one past trial and one future step.

    Add observed VFE and policy KL to the policy average of KL(candidate ||
    prediction) plus risk and ambiguity under the candidate. Rows of
    future_beliefs index actions. Zero-weight policies contribute zero.
    """
    q = _law("trial", trial)
    a, b = _model(q, likelihood, transition)
    w = _law("policy_weights", policy_weights)
    pi = _law("policy_prior", policy_prior)
    candidates = _law("future_beliefs", future_beliefs, 2, axis=1)
    if (
        w.size != b.shape[2]
        or pi.size != w.size
        or candidates.shape != (w.size, q.size)
    ):
        raise ValueError(
            "expected one policy per action and future_beliefs[action,state]"
        )
    log_c = _log_preferences(a.shape[0], preferences, preference_logits)
    past = observed_vfe(observation, q, prior, a)
    total = past + _kl(w, pi)
    for u in np.flatnonzero(w):
        r = _predict(b[:, :, u], q)
        total += float(w[u]) * (
            _kl(candidates[u], r) + _efe(a, candidates[u], log_c).total
        )
    return total
