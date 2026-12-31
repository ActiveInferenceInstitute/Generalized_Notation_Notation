"""Independent, prior-first filtering diagnostics in nats.

Condition q[t] on y[t]. The control at t changes the prior at t+1.
Use the reported trial density, not the optimal posterior, to compute F.
No smoothing, parameter learning, or native policy score is implied.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _array(values: Any, shape: tuple[int, ...], name: str) -> Array:
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} requires finite numbers of shape {shape}")
    return a.astype(float)


def _law(values: Any, shape: tuple[int, ...], name: str, axis: int = 0) -> Array:
    a = _array(values, shape, name)
    mass = a.sum(axis=axis, keepdims=True)
    if np.any(a < 0) or np.any(a > 1) or not np.allclose(mass, 1, atol=1e-6, rtol=0):
        raise ValueError(f"Invalid probability mass in {name}")
    # Float32 backend receipts can have small summation residuals.
    return a / mass


def _indices(values: Any, steps: int, size: int, name: str) -> NDArray[np.intp]:
    a = np.asarray(values)
    if (
        a.shape != (steps,)
        or (steps and a.dtype.kind not in "iu")
        or np.any((a < 0) | (a >= size))
    ):
        raise ValueError(
            f"{name} requires {steps} zero-based integer indices below {size}"
        )
    return a.astype(np.intp)


def _log(a: Array) -> Array:
    return np.log(a, where=a > 0, out=np.zeros_like(a))


def _series(kl: Array, nll: Array, surprise: Array, entropy: Array) -> dict[str, Any]:
    total = kl + nll
    return {
        "units": "nats",
        "convention": "F = KL(q_t || predictive prior_t) - E_q log p(y_t | s_t)",
        "vfe": total.tolist(),
        "complexity": kl.tolist(),
        "expected_negative_log_likelihood": nll.tolist(),
        "predictive_surprisal": surprise.tolist(),
        "posterior_kl_gap": (total - surprise).tolist(),
        "posterior_entropy": entropy.tolist(),
    }


class OutsideSupportError(ValueError):
    """No finite observed F. Preserve separate quantities that remain defined."""

    def __init__(self, diagnostics: dict[str, Any]) -> None:
        super().__init__("Positive trial mass outside model support")
        self.diagnostics = diagnostics


def categorical_energy(data: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct categorical priors. Score one-step alternatives only for explicit logits."""
    fixed = data.get("inference_contract") == "bnlearn_fixed_action_filter_v1"
    p = data["parameters"] if fixed else data["filter_inputs"]
    t, n = np.shape(data["beliefs"])
    m = len(p["A"])
    if not min(t, n, m) or data.get("num_timesteps", t) != t:
        raise ValueError("Inconsistent filter dimensions")
    q = _law(data["beliefs"], (t, n), "beliefs", 1)
    a = _law(p["A"], (m, n), "A")
    y = _indices(data["observations"], t, m, "observations")
    prior = np.empty_like(q)
    prior[0] = _law(p["D"], (n,), "D")
    logits = p.get("preference_logits")
    schedule = p.get("B_schedule")
    if schedule is not None and (
        len(schedule) not in (t - 1, t) or not schedule or p.get("B") is not None
    ):
        raise ValueError("B_schedule must cover the transitions without a competing B")
    if t > 1 or logits is not None:
        raw = schedule[0] if schedule else p["B"]
        k = np.shape(raw)[-1]
        b = _law(raw, (n, n, k), "B")
        if not k:
            raise ValueError("Missing transition slices")
        if fixed:
            u = _indices(data["transition_actions"], t - 1, k, "transition_actions")
        elif data.get("control_mode") == "none" and k == 1 and data["actions"] == []:
            u = np.zeros(t - 1, dtype=np.intp)
        else:
            u = _indices(data["actions"], t, k, "actions")[:-1]
        # Keep memory independent of the horizon for stationary transition tables.
        for i, action in enumerate(u):
            if schedule:
                b = _law(schedule[i], (n, n, k), "B_schedule")
            prior[i + 1] = b[:, :, action] @ q[i]
    likelihood = a[y]
    evidence = np.sum(likelihood * prior, axis=1)
    if np.any(evidence <= 0):
        raise ValueError("Impossible observation under predictive prior")
    outside = np.sum(np.where((prior == 0) | (likelihood == 0), q, 0), axis=1)
    surprise = -np.log(evidence)
    entropy = -np.sum(q * _log(q), axis=1)
    out: dict[str, Any] = {}
    if logits is not None and schedule is None:
        c = _array(logits, (m,), "preference_logits")
        # Remove the shared offset before adding the log normalizer. Adding
        # log(2) to two identical logits near 1e20 loses the entire correction.
        with np.errstate(over="ignore"):
            shifted = c - c.max()
        if not np.isfinite(shifted).all():
            raise ValueError("Preference logit range exceeds float64")
        log_c = shifted - np.logaddexp.reduce(shifted)
        ambiguity = np.empty((t, k))
        risk = np.empty_like(ambiguity)
        info = np.empty_like(ambiguity)
        channel_entropy = -(a * _log(a)).sum(axis=0)
        for action in range(k):
            r = q @ b[:, :, action].T
            obs = r @ a.T
            ambiguity[:, action] = r @ channel_entropy
            risk[:, action] = np.sum(obs * (_log(obs) - log_c), axis=1)
            info[:, action] = -np.sum(obs * _log(obs), axis=1) - ambiguity[:, action]
        out.update(
            efe_convention="G[t,a] = risk against softmax(C) + ambiguity at t+1; lower is better",
            efe_by_action=(risk + ambiguity).tolist(),
            risk=risk.tolist(),
            ambiguity=ambiguity.tolist(),
            information_gain=info.tolist(),
        )
    # Future action scores use q, B, A and preferences. They do not require
    # q to be absolutely continuous with respect to the current observation.
    if np.any(outside > 0):
        raise OutsideSupportError(
            {
                **out,
                "units": "nats",
                "outside_support_mass": outside.tolist(),
                "predictive_surprisal": surprise.tolist(),
                "posterior_entropy": entropy.tolist(),
            }
        )
    return {
        "family": "categorical",
        **_series(
            np.sum(q * (_log(q) - _log(prior)), axis=1),
            -np.sum(q * _log(likelihood), axis=1),
            surprise,
            entropy,
        ),
        **out,
    }


def _cov(a: Array) -> Array:
    if not np.allclose(a, a.swapaxes(-1, -2), rtol=1e-6, atol=1e-8):
        raise ValueError("Asymmetric covariance")
    return (a + a.swapaxes(-1, -2)) / 2


def _logdet(a: Array) -> Array:
    diagonal = np.diagonal(np.linalg.cholesky(a), axis1=-2, axis2=-1)
    half: Array = np.log(diagonal).sum(axis=-1)
    return 2 * half


def _quad(x: Array, cov: Array) -> Array:
    return np.sum(x * np.linalg.solve(cov, x[..., None])[..., 0], axis=-1)


def gaussian_energy(data: dict[str, Any]) -> dict[str, Any]:
    """Gaussian KL and expected negative log density including normalizing constants."""
    p = data["parameters"]
    t, n = np.shape(data["beliefs"])
    m = len(p["H"])
    if (
        not min(t, n, m)
        or data.get("num_timesteps") != t
        or data.get("initial_time") != "first_observation_uses_prior"
        or data.get("inference_mode") != "gaussian_filtering"
        or data.get("conditioning_horizon") != list(range(1, t + 1))
    ):
        raise ValueError("Expected a prior-first Gaussian filtering horizon")
    q = _array(data["beliefs"], (t, n), "beliefs")
    cov = _cov(_array(data["posterior_cov"], (t, n, n), "posterior_cov"))
    y = _array(data["observations_continuous"], (t, m), "observations")
    f = _array(p["F"], (n, n), "F")
    h = _array(p["H"], (m, n), "H")
    noise = _cov(_array(p["R"], (m, m), "R"))
    process = _cov(_array(p["Q"], (n, n), "Q"))
    if np.linalg.eigvalsh(process).min() < -1e-10:
        raise ValueError("Indefinite process noise")
    prior = np.empty_like(q)
    prior[0] = _array(p["prior_mean"], (n,), "prior_mean")
    prior[1:] = q[:-1] @ f.T + _array(data["controls"], (t, n), "controls")[:-1]
    var = np.empty_like(cov)
    var[0] = _cov(_array(p["prior_cov"], (n, n), "prior_cov"))
    var[1:] = f @ cov[:-1] @ f.T + process
    logdet = _logdet(cov)
    kl = 0.5 * (
        _logdet(var)
        - logdet
        - n
        + np.trace(np.linalg.solve(var, cov), axis1=1, axis2=2)
        + _quad(q - prior, var)
    )
    constant = m * np.log(2 * np.pi)
    nll = 0.5 * (
        constant
        + _logdet(noise)
        + _quad(y - q @ h.T, noise)
        + np.trace(np.linalg.solve(noise, h @ cov @ h.T), axis1=1, axis2=2)
    )
    predictive = h @ var @ h.T + noise
    surprise = 0.5 * (
        constant + _logdet(predictive) + _quad(y - prior @ h.T, predictive)
    )
    return {
        "family": "gaussian",
        **_series(kl, nll, surprise, 0.5 * (n * np.log(2 * np.pi * np.e) + logdet)),
    }


def filter_energy(data: dict[str, Any]) -> dict[str, Any] | None:
    """Return independent diagnostics only when the payload declares adequate inputs."""
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if data.get("inference_contract") == "gnn_lgssm_filter_v1":
            return gaussian_energy(data)
        if (
            data.get("filter_inputs") is not None
            or data.get("inference_contract") == "bnlearn_fixed_action_filter_v1"
        ):
            return categorical_energy(data)
    return None
