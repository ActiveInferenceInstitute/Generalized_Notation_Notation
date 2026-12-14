"""Score one coupled path under three distinct Gaussian questions.

Run from the checkout with uv run --frozen python examples/gaussian_paths/compare.py.
See README.md for assumptions and the all-beliefs optimality argument.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import cholesky, solve
from scipy.linalg import block_diag

from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.render.pomdp_processor import pomdp_to_gnn_spec

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "input/gnn_files/continuous/joint_gaussian_agents.md"
)


def _vector(x, n):
    if x.shape != (n,) or not np.all(np.isfinite(x)):
        raise ValueError("Expected a finite vector of the declared dimension")


def _covariance(cov, n):
    if (
        not n
        or cov.shape != (n, n)
        or not np.all(np.isfinite(cov))
        or not np.allclose(cov, cov.T, atol=1e-12, rtol=0)
    ):
        raise ValueError(
            "Expected a finite symmetric covariance of the declared dimension"
        )
    try:
        cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("A positive definite covariance is required") from exc


def logdet(cov):
    return 2 * np.log(np.diag(cholesky(cov))).sum()


@dataclass(frozen=True)
class Gaussian:
    mean: np.ndarray
    cov: np.ndarray

    def __post_init__(self):
        _vector(self.mean, self.mean.size)
        _covariance(self.cov, self.mean.size)

    def kl(self, other):
        """KL(self || other), in nats."""
        _vector(other.mean, self.mean.size)
        diff = self.mean - other.mean
        return 0.5 * (
            np.trace(solve(other.cov, self.cov))
            + diff @ solve(other.cov, diff)
            - diff.size
            + logdet(other.cov)
            - logdet(self.cov)
        )


@dataclass(frozen=True)
class Sensor:
    h: np.ndarray
    noise: np.ndarray

    def __post_init__(self):
        if self.h.ndim != 2 or not self.h.shape[1] or not np.all(np.isfinite(self.h)):
            raise ValueError("Expected a finite observation matrix")
        _covariance(self.noise, self.h.shape[0])

    def output(self, b):
        _vector(b.mean, self.h.shape[1])
        return Gaussian(self.h @ b.mean, self.h @ b.cov @ self.h.T + self.noise)

    def posterior(self, prior, reading):
        """Condition the entire latent path on its recorded observations."""
        _vector(reading, len(self.h))
        pred = self.output(prior)
        gain = solve(pred.cov, self.h @ prior.cov).T
        residual = np.eye(prior.mean.size) - gain @ self.h
        return Gaussian(
            prior.mean + gain @ (reading - pred.mean),
            residual @ prior.cov @ residual.T + gain @ self.noise @ gain.T,
        )

    def vfe(self, prior, b, reading):
        """State KL plus the expected negative log likelihood of fixed data."""
        _vector(reading, len(self.h))
        delta = reading - self.h @ b.mean
        return b.kl(prior) + 0.5 * (
            len(delta) * np.log(2 * np.pi)
            + logdet(self.noise)
            + delta @ solve(self.noise, delta)
            + np.trace(solve(self.noise, self.h @ b.cov @ self.h.T))
        )

    def efe(self, forecast, preference):
        """Predictive risk plus conditional differential entropy."""
        ambiguity = 0.5 * (len(self.h) * np.log(2 * np.pi * np.e) + logdet(self.noise))
        return self.output(forecast).kl(preference) + ambiguity

    def prospective(self, prior, b, preference):
        """One prospective GFE term for the joint path and fixed controls."""
        return b.kl(prior) + self.efe(b, preference)

    def _precision(self, prior, preference):
        """The quadratic form K on displacements of the state mean."""
        h = self.h
        _vector(prior.mean, h.shape[1])
        _vector(preference.mean, h.shape[0])
        return solve(prior.cov, np.eye(h.shape[1])) + h.T @ solve(preference.cov, h)

    def preference_regret(self, prior, old, new):
        """Excess J under a new preference when retaining the old optimum."""
        precision = self._precision(prior, old)
        if not np.array_equal(old.cov, new.cov):
            raise ValueError("The two preferences must have the same covariance")
        shift = self.h.T @ solve(old.cov, new.mean - old.mean)
        return 0.5 * shift @ solve(precision, shift)

    def minimizer(self, prior, preference):
        """Optimal future law even for rank-deficient rectangular sensors."""
        h = self.h
        precision = self._precision(prior, preference)
        rhs = solve(prior.cov, prior.mean) + h.T @ solve(
            preference.cov, preference.mean
        )
        mean = solve(precision, rhs)

        # B.T K B = I. Full right singular vectors retain every null mode.
        basis = solve(cholesky(precision).T, np.eye(h.shape[1]))
        channel = solve(cholesky(self.noise), h @ basis)
        _, singular, vt = np.linalg.svd(channel, full_matrices=True)
        lam = np.zeros(h.shape[1])
        lam[: len(singular)] = singular**2
        scale = 1 + lam / (0.5 + np.hypot(0.5, lam))
        directions = basis @ vt.T
        return Gaussian(mean, (directions * scale) @ directions.T)


def trajectory():
    """Read the checked-in model and build its joint forecast in time order."""
    model = extract_pomdp_from_file(SOURCE, on_error="raise")
    parameters = pomdp_to_gnn_spec(model)["initial_parameterization"]
    f, h, q, r, m, p, u, actions, readings = (
        np.asarray(parameters[name], dtype=float)
        for name in (
            "F",
            "H",
            "Q",
            "R",
            "prior_mean",
            "prior_cov",
            "control_matrix",
            "control_sequence",
            "observation_sequence",
        )
    )
    steps = len(readings)
    # D x = (x_0, x_1 - F x_0, ...). The innovations are independent.
    d = np.eye(steps * m.size) - np.kron(np.eye(steps, k=-1), f)
    offsets = np.concatenate([m, (actions @ u.T).ravel()])
    innovations = block_diag(p, np.kron(np.eye(steps - 1), q))
    prior = Gaussian(solve(d, offsets), solve(d, solve(d, innovations).T))
    sensor = Sensor(np.kron(np.eye(steps), h), np.kron(np.eye(steps), r))
    # A separate pedagogical choice, absent from the model and its filter.
    n = readings.size
    preference = Gaussian(np.zeros(n), np.eye(n) + np.ones((n, n)) / n)
    return prior, sensor, readings.ravel(), preference


if __name__ == "__main__":
    prior, sensor, y, c = trajectory()
    posterior = sensor.posterior(prior, y)
    best = sensor.minimizer(prior, c)
    print("Observed VFE at the path posterior (nats)", sensor.vfe(prior, posterior, y))
    print("Forecast EFE (nats)", sensor.efe(prior, c))
    print("Minimum prospective GFE term (nats)", sensor.prospective(prior, best, c))
    print(
        "Forecast gap from both KL terms (nats)",
        prior.kl(best) + sensor.output(prior).kl(sensor.output(best)),
    )
    print("Terminal posterior mean", posterior.mean[-3:])

    changed = Gaussian(c.mean + 0.5, c.cov)
    print(
        "Regret after shifting every preference mean by 0.5 (nats)",
        sensor.preference_regret(prior, c, changed),
    )
    print("Preference KL bound (nats)", c.kl(changed))
