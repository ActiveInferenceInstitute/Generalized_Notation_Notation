"""Strict finite costs in nats for a single state factor.

A[observation, state] and B[next_state, state, action] are column stochastic.
All inputs are checked, including unused actions. Zero-mass terms contribute
zero. Requests for impossible observations or infinite costs raise ValueError.
"""

import math
from dataclasses import dataclass, field
from itertools import chain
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


def _logit_costs(logits: ArrayLike) -> tuple[_Vector, _Vector]:
    # Keep differences before the shared log-normalizer can round them away.
    x = _array("preference_logits", logits, 1)
    with np.errstate(over="ignore", under="ignore"):
        loss = x.max() - x
        log_c = -loss - math.log(float(np.exp(-loss).sum()))
    if not np.isfinite(log_c).all():
        raise ValueError("logit range exceeds float64")
    return log_c, x


def _log_preferences(
    n: int, probabilities: ArrayLike | None, logits: ArrayLike | None
) -> _Vector:
    if probabilities is not None and logits is None:
        c = _law("preferences", probabilities)
        log_c = np.full(c.shape, -np.inf)
        np.log(c, out=log_c, where=c > 0)
    elif probabilities is None and logits is not None:
        log_c, _ = _logit_costs(logits)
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


def _efe(a: _Vector | None, r: _Vector, log_c: _Vector) -> EFEComponents:
    # Keep the identity channel implicit for a terminal state readout.
    y = r if a is None else _predict(a, r)
    return _efe_at_outcomes(a, r, y, log_c)


def _efe_at_outcomes(
    a: _Vector | None,
    r: _Vector,
    y: _Vector,
    log_c: _Vector,
) -> EFEComponents:
    use = y > 0
    if not np.isfinite(log_c[use]).all():
        raise ValueError("predicted observations outside preference support")
    risk = y[use] @ (np.log(y[use]) - log_c[use])
    # Compute information directly under the joint law. A row outside
    # predictive support can still be positive in an unreachable state.
    log_y = np.zeros_like(y)
    np.log(y, out=log_y, where=use)
    if a is None:
        ambiguity = 0.0
        info = math.fsum(-r * log_y)
    else:
        log_a = np.zeros_like(a)
        np.log(a, out=log_a, where=a > 0)
        ambiguity = -float((a * log_a).sum(axis=0) @ r)
        info = math.fsum((a * (log_a - log_y[:, None])).sum(axis=0) * r)
    if not math.isfinite(float(risk + ambiguity)):
        raise ValueError("expected cost exceeds float64 range")
    surprisal = -float(y[use] @ log_c[use])
    if not math.isfinite(surprisal):
        raise ValueError("preference surprisal exceeds float64 range")
    return EFEComponents(float(risk), ambiguity, surprisal, float(info))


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


@dataclass(frozen=True, slots=True)
class ControlValue:
    """Minimum costs in nats for a fixed action and report-dependent actions.

    fixed_costs[action] uses the prior. conditional_costs[report, action]
    uses each posterior. actions[report] and fixed_action choose the first
    minimum of the cost contrasts. An unreachable report has zero costs and
    action -1. Gain retains contrasts below the spacing of the absolute costs.
    """

    fixed_costs: _Vector
    conditional_costs: _Vector
    fixed_action: int
    actions: NDArray[np.intp]
    fixed: float
    observed: float
    _gain: float | None = field(default=None, repr=False)

    @property
    def gain(self) -> float:
        """Use direct cost contrasts when available, even if display costs tie."""
        return self.fixed - self.observed if self._gain is None else self._gain


@dataclass(frozen=True, slots=True)
class SensingResult:
    """Predictive evidence[report] and mutual_information between state and report.

    posterior[report, state] and action_posterior[report, action] have zero
    rows for unreachable reports. preference and efe separately optimize
    terminal preference surprisal and terminal expected free energy in nats.
    """

    evidence: _Vector
    posterior: _Vector
    mutual_information: float
    preference: ControlValue
    efe: ControlValue
    action_posterior: _Vector


def _loss_groups(
    logits: _Vector,
) -> tuple[_Vector, NDArray[np.intp], list[tuple[int, NDArray[np.intp]]]]:
    """Group by raw logits, since distinct values can share a rounded loss."""
    order = np.argsort(logits)
    levels = logits[order]
    start = np.r_[0, np.flatnonzero(levels[1:] != levels[:-1]) + 1]
    first = order[start]
    levels = logits[first]
    counts = np.diff(start, append=order.size)
    repeated = [
        (int(k), order[start[k] : start[k] + counts[k]])
        for k in np.flatnonzero(counts > 1)
    ]

    # Shift by the point of the logit interval nearest zero. Its magnitude
    # never exceeds that of a level, so FastTwoSum retains both parts of
    # origin - level. The shared origin cancels for probability laws.
    origin = np.clip(0.0, levels[0], levels[-1])
    high = origin - levels
    low = origin - (levels + high)
    parts = np.stack([high, low], axis=1) if low.any() else high[:, None]
    return parts, first, repeated


def _preference_contrasts(mass: _Vector, loss: _Vector, anchor: int) -> _Vector:
    """Compare terminal laws before adding their common preference cost."""
    try:
        return np.array(
            [math.fsum(((row - mass[anchor])[:, None] * loss).flat) for row in mass]
        )
    except OverflowError as exc:
        raise ValueError("preference contrast exceeds float64 range") from exc


def _control_value(
    costs: _Vector,
    evidence: _Vector,
    contrasts: _Vector,
    information: _Vector | None = None,
) -> ControlValue:
    fixed, conditional = costs[0], costs[1:]
    scores = contrasts
    if information is not None:
        anchor = costs.argmin(axis=1, keepdims=True)
        ref = np.take_along_axis(information, anchor, axis=1)
        scores = contrasts - (information - ref)
    best = int(scores[0].argmin())
    actions = scores[1:].argmin(axis=1)
    rows = np.arange(evidence.size)
    observed = float(evidence @ conditional[rows, actions])
    if not math.isfinite(observed):
        raise ValueError("expected cost exceeds float64 range")

    # Prior preference cost equals its report-weighted conditional average.
    # Compare actions *within* each row, credit the selected conditional
    # information, then charge the fixed action's unconditional information.
    advantage = contrasts[1:, best] - contrasts[1:][rows, actions]
    summands = (evidence * advantage).tolist()
    if information is not None:
        summands.extend(evidence * information[1:][rows, actions])
        summands.append(-float(information[0, best]))
    gain = math.fsum(summands)
    actions[evidence == 0] = -1
    return ControlValue(
        fixed, conditional, best, actions, float(fixed[best]), observed, gain
    )


def _action_posterior(costs: _Vector, prior: _Vector, precision: float) -> _Vector:
    # Center on the best *supported* action before multiplying by precision.
    support = prior > 0
    active = costs[:, support]
    with np.errstate(over="ignore", under="ignore"):
        scores = np.log(prior[support]) - precision * (
            active - active.min(axis=1, keepdims=True)
        )
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    result = np.zeros_like(costs)
    result[:, support] = weights / weights.sum(axis=1, keepdims=True)
    return result


def evaluate_sensing(
    A: ArrayLike,
    B: ArrayLike,
    D: ArrayLike,
    C: ArrayLike,
    *,
    F: ArrayLike | None = None,
    habits: ArrayLike | None = None,
    precision: float = 1.0,
) -> SensingResult:
    """Compare fixed and contingent control after one report, in nats.

    Draw state from D[state] and report from A[report, state]. After the
    action, use B[next, state, action] then F[outcome, next] (identity by
    default). These laws sum to one on axis 0. C[outcome] contains finite
    log preferences normalized with log-softmax.

    Compute each fixed cost under D. For observed costs, minimize within
    each reachable report then average using its predictive probability.
    Terminal EFE subtracts next-state/outcome information from preference
    surprisal. Initial state/report information is returned separately.

    The soft action posterior is proportional to habits[action] times
    exp(-precision * conditional EFE). Habits form a probability vector
    (uniform by default). Precision is finite and nonnegative. Neither
    affects the minima. Invalid inputs and lost model support raise ValueError.
    """
    d = _law("D", D)
    a = _law("A", A, 2)
    b = _law("B", B, 3)
    if a.shape[1] != d.size or b.shape[1] != d.size:
        raise ValueError("expected A[report,state], B[next,state,action] and D[state]")
    f = None if F is None else _law("F", F, 2)
    if f is not None and f.shape[1] != b.shape[0]:
        raise ValueError("expected F[outcome,next] matching B[next,state,action]")
    log_c, logits = _logit_costs(C)
    if log_c.size != (b.shape[0] if f is None else f.shape[0]):
        raise ValueError("one preference per observation required")
    n_actions = b.shape[2]
    prior = (
        np.full(n_actions, 1 / n_actions) if habits is None else _law("habits", habits)
    )
    if prior.size != n_actions:
        raise ValueError("expected one habit per action")
    gamma = float(_array("precision", precision, 0))
    if gamma < 0:
        raise ValueError("precision must be nonnegative")

    joint = a * d
    if np.any((joint == 0) & (a > 0) & (d > 0)):
        raise ValueError("report joint underflow lost positive support")
    evidence = joint.sum(axis=1)
    reachable = evidence > 0
    posterior = np.zeros_like(joint)
    posterior[reachable] = joint[reachable] / evidence[reachable, None]
    information = math.fsum(
        float(evidence[r]) * _kl(posterior[r], d) for r in np.flatnonzero(reachable)
    )

    # Row zero holds the prior calculation shared by both objectives.
    preference = np.zeros((1 + evidence.size, n_actions))
    efe = np.zeros_like(preference)
    contrasts = np.zeros_like(preference)
    terminal_info = np.zeros_like(preference)
    soft_costs = np.zeros_like(preference)
    # Equal-loss outcomes contribute only through their combined probability.
    loss, first, repeated = _loss_groups(logits)
    mass = np.empty((n_actions, first.size))
    for i, belief in enumerate(chain((d,), posterior)):
        if i and not reachable[i - 1]:
            continue
        for u in range(n_actions):
            r = _predict(b[:, :, u], belief)
            y = r if f is None else _predict(f, r)
            terms = _efe_at_outcomes(f, r, y, log_c)
            preference[i, u] = terms.preference_surprisal
            efe[i, u] = terms.total
            terminal_info[i, u] = terms.mutual_information
            mass[u] = y[first]
            for k, group in repeated:
                mass[u, k] = math.fsum(y[group])
        anchor = int(preference[i].argmin())
        contrasts[i] = _preference_contrasts(mass, loss, anchor)
        if i:
            # An excluded cheap action can hide all supported differences.
            supported = int(np.where(prior > 0, efe[i], np.inf).argmin())
            relative = (
                contrasts[i]
                if anchor == supported
                else _preference_contrasts(mass, loss, supported)
            )
            soft_costs[i] = relative - (terminal_info[i] - terminal_info[i, supported])

    policy = _action_posterior(soft_costs[1:], prior, gamma)
    policy[~reachable] = 0
    return SensingResult(
        evidence,
        posterior,
        information,
        _control_value(preference, evidence, contrasts),
        _control_value(efe, evidence, contrasts, terminal_info),
        policy,
    )
