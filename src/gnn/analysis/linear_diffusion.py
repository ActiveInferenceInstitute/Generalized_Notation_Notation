"""Sampling, filtering and smoothing for passive linear Itô diffusions.

The caller supplies a continuous generator M and instantaneous covariance
W = L L.T. Existing GNN transition matrices are discrete laws. Nothing here
attempts to recover a generator from them or to reinterpret a file's dt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gnn.extract.continuous_spec import extract_continuous_spec

_Array = NDArray[np.float64]


def _real(value: ArrayLike, label: str) -> _Array:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"{label} requires finite real values")
    out = np.array(raw, dtype=float, copy=True)
    if not np.isfinite(out).all():
        raise ValueError(f"{label} is outside the float64 range")
    return out


def _symmetric(matrix: _Array) -> _Array:
    return 0.5 * matrix + 0.5 * matrix.T


def _covariance(value: ArrayLike, n: int, label: str, *, strict: bool = True) -> _Array:
    matrix = _real(value, label)
    if matrix.shape != (n, n):
        raise ValueError(f"{label} must have shape {(n, n)}")
    scale = float(np.max(np.abs(matrix)))
    tol = 64 * n * np.finfo(float).eps * scale
    if not np.allclose(matrix, matrix.T, atol=tol, rtol=0):
        raise ValueError(f"{label} must be symmetric")
    matrix = _symmetric(matrix)
    smallest = np.linalg.eigvalsh(matrix)[0]
    if strict and smallest <= 0:
        raise ValueError(f"{label} must be positive definite")
    if smallest < -tol:
        raise ValueError(f"{label} must be positive semidefinite")
    return matrix


def _dynamics(drift: ArrayLike, spectral_density: ArrayLike) -> tuple[_Array, _Array]:
    M = _real(drift, "drift")
    if M.ndim != 2 or not M.size or M.shape[0] != M.shape[1]:
        raise ValueError("drift must be a nonempty square matrix")
    return M, _covariance(spectral_density, len(M), "spectral_density", strict=False)


def discretize_linear_diffusion(
    drift: ArrayLike, spectral_density: ArrayLike, interval: float
) -> tuple[_Array, _Array]:
    """Return F and Q for one gap in dx = M x dt + L dB with W = L L.T.

    Time zero gives the identity and zero covariance. For a positive gap
    the block exponential integrates process noise along the whole flow.
    Evaluate on a short interval and double the Gaussian transition to
    avoid exponential growth of the auxiliary inverse-flow block during
    long gaps in dissipative systems.
    """
    M, W = _dynamics(drift, spectral_density)
    return _sample(M, W, interval)


def _sample(M: _Array, W: _Array, interval: float) -> tuple[_Array, _Array]:
    gap = _real(interval, "interval")
    if gap.ndim or gap < 0:
        raise ValueError("interval must be a nonnegative scalar")
    n = len(M)
    h = float(gap)
    if h == 0:
        return np.eye(n), np.zeros_like(M)
    from scipy.linalg import expm

    size = float(np.linalg.norm(M, ord=np.inf)) * h
    if not math.isfinite(size):
        raise ValueError("drift times interval is outside the numerical range")
    power = math.ceil(math.log2(max(1.0, size)))
    step = math.ldexp(h, -power)
    with np.errstate(over="raise", invalid="raise"):
        block = expm(step * np.block([[M, W], [np.zeros_like(M), -M.T]]))
        F = block[:n, :n]
        Q = _symmetric(block[:n, n:] @ F.T)
        for _ in range(power):
            Q = _symmetric(F @ Q @ F.T + Q)
            F = F @ F
    if not np.isfinite(F).all() or not np.isfinite(Q).all():
        raise FloatingPointError("nonfinite sampled transition")
    return F, Q


@dataclass(frozen=True)
class GaussianTrajectory:
    """One row per time, with the observed-data log density in nats."""

    filtered_mean: _Array
    filtered_cov: _Array
    smoothed_mean: _Array
    smoothed_cov: _Array
    log_evidence: float


class LinearDiffusion:
    """A time-homogeneous linear SDE with noisy linear observations.

    State coordinates and time units are common to all six arrays. Observation
    noise is independent between epochs and independent of the process and
    prior. The prior describes the state at the first observation time.
    """

    def __init__(
        self,
        drift: ArrayLike,
        spectral_density: ArrayLike,
        H: ArrayLike,
        R: ArrayLike,
        prior_mean: ArrayLike,
        prior_cov: ArrayLike,
    ) -> None:
        self.drift, self.spectral_density = _dynamics(drift, spectral_density)
        n = len(self.drift)
        self.H = _real(H, "H")
        if self.H.ndim != 2 or not self.H.size or self.H.shape[1] != n:
            raise ValueError("H needs one column per state and at least one row")
        self.R = _covariance(R, len(self.H), "R")
        self.prior_mean = _real(prior_mean, "prior_mean")
        if self.prior_mean.shape != (n,):
            raise ValueError("prior_mean must be a vector with one entry per state")
        self.prior_cov = _covariance(prior_cov, n, "prior_cov")
        for arr in (
            self.drift,
            self.spectral_density,
            self.H,
            self.R,
            self.prior_mean,
            self.prior_cov,
        ):
            arr.setflags(write=False)

    def transition(self, interval: float) -> tuple[_Array, _Array]:
        """Sample the same law at any specified nonnegative interval."""
        return _sample(self.drift, self.spectral_density, interval)

    def regular_spec(self, interval: float, num_timesteps: int) -> dict[str, Any]:
        """Build a regular parameter block and enforce GNN's native admission.

        The downstream continuous extractor requires strictly positive Q,
        even though the diffusion can have singular instantaneous noise.
        """
        F, Q = self.transition(interval)
        spec = {
            "model_name": "Sampled linear diffusion",
            "model_kind": "continuous",
            "model_parameters": {"num_timesteps": num_timesteps, "dt": float(interval)},
            "initialparameterization": {
                "F": F.tolist(),
                "H": self.H.tolist(),
                "Q": Q.tolist(),
                "R": self.R.tolist(),
                "prior_mean": self.prior_mean.tolist(),
                "prior_cov": self.prior_cov.tolist(),
            },
        }
        parsed = extract_continuous_spec(spec)
        # Return JSON primitives even when the caller used NumPy scalars.
        spec["model_parameters"] = {
            "num_timesteps": parsed.num_timesteps,
            "dt": parsed.dt,
        }
        return spec

    def infer(
        self,
        times: ArrayLike,
        measurements: ArrayLike,
        *,
        observed: ArrayLike | None = None,
    ) -> GaussianTrajectory:
        """Condition on a fixed schedule with optional measured-channel masks.

        Supply strictly increasing times and a finite T by m matrix. False
        mask entries omit channels. A fully masked row propagates the state
        without adding likelihood. Smoothing uses every observed entry.
        """
        t = _real(times, "times")
        y = _real(measurements, "measurements")
        if t.ndim != 1 or not t.size or np.any(t[1:] <= t[:-1]):
            raise ValueError("times must be a nonempty strictly increasing vector")
        if y.shape != (len(t), len(self.H)):
            raise ValueError("measurements must have shape (times, channels)")
        mask = np.ones_like(y, dtype=bool) if observed is None else np.asarray(observed)
        if mask.dtype.kind != "b" or mask.shape != y.shape:
            raise ValueError("observed must be a Boolean mask matching measurements")

        n = len(self.drift)
        means = np.empty((len(t), n))
        covs = np.empty((len(t), n, n))
        m, P = self.prior_mean, self.prior_cov
        log_density = 0.0
        transitions = []
        with np.errstate(over="raise", invalid="raise"):
            for k, keep in enumerate(mask):
                if k:
                    F, Q = self.transition(float(t[k] - t[k - 1]))
                    transitions.append((F, Q))
                    m = F @ m
                    P = _symmetric(F @ P @ F.T + Q)
                if keep.any():
                    m, P, score = _condition(
                        m, P, self.H[keep], self.R[np.ix_(keep, keep)], y[k, keep]
                    )
                    log_density += score
                means[k], covs[k] = m, P

            smoothed = means.copy()
            variances = covs.copy()
            for k in reversed(range(len(transitions))):
                F, Q = transitions[k]
                predicted = _symmetric(F @ covs[k] @ F.T + Q)
                J = _gain(covs[k] @ F.T, np.linalg.cholesky(predicted))
                smoothed[k] += J @ (smoothed[k + 1] - F @ means[k])
                # Conditional covariance in Joseph form, plus uncertainty
                # in the smoothed next state. Avoid subtraction of near equals.
                A = np.eye(n) - J @ F
                variances[k] = _symmetric(
                    A @ covs[k] @ A.T + J @ (Q + variances[k + 1]) @ J.T
                )
        if not math.isfinite(log_density) or not all(
            np.isfinite(a).all() for a in (means, covs, smoothed, variances)
        ):
            raise FloatingPointError("nonfinite diffusion inference")
        return GaussianTrajectory(means, covs, smoothed, variances, log_density)


def _gain(cross: _Array, L: _Array) -> _Array:
    """Solve gain times L L.T equals the cross covariance."""
    return np.linalg.solve(L.T, np.linalg.solve(L, cross.T)).T


def _condition(
    m: _Array, P: _Array, H: _Array, R: _Array, y: _Array
) -> tuple[_Array, _Array, float]:
    error = y - H @ m
    cross = P @ H.T
    L = np.linalg.cholesky(_symmetric(H @ cross + R))
    K = _gain(cross, L)
    whitened = np.linalg.solve(L, error)
    score = -0.5 * (
        len(y) * math.log(2 * math.pi)
        + 2 * np.log(np.diag(L)).sum()
        + whitened @ whitened
    )
    A = np.eye(len(m)) - K @ H
    return m + K @ error, _symmetric(A @ P @ A.T + K @ R @ K.T), float(score)
