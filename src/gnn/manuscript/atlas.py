"""Paired state-space examples behind the manuscript's visual introduction.

The public Markdown parser supplies A[o,s], B[next,previous,action] and D[s].
All entropies use natural logarithms. This is exact enumeration of a binary
model and a one-dimensional variational family, with no backend dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isclose, isfinite, log
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from gnn.parsers import GNNParsingSystem

SOURCE = Path("input/gnn_files/basics/static_perception.md")
OSCILLATOR = Path("input/gnn_files/continuous/damped_oscillator_bias.md")
Array = NDArray[np.float64]
Pair = tuple[float, float]


def _probability(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"Expected a probability in [0,1], got {value!r}")
    return value


def _binary(x: float) -> Pair:
    return _probability(x), 1 - x


def _pair(row: list[float]) -> Pair:
    x, y = row
    return _probability(x), _probability(y)


def _unit(row: Pair) -> None:
    if not isclose(fsum(row), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Non-stochastic vector {row!r}")


def entropy(x: float) -> float:
    """Binary Shannon entropy, using the continuous limit at both endpoints."""
    return -fsum(p * log(p) for p in _binary(x) if p)


@dataclass(frozen=True)
class BinaryChannel:
    """Strictly positive sensor and prior keep displayed ratios finite."""

    likelihood: tuple[Pair, Pair]
    transitions: tuple[tuple[Pair, Pair], tuple[Pair, Pair]]
    prior: Pair

    @classmethod
    def read(cls, path: Path) -> BinaryChannel:
        result = GNNParsingSystem().parse_file(path)
        if not result.success or result.model is None:
            raise ValueError(f"Could not parse {path}: {result.errors}")
        model = result.model

        def parameter(name: str, dimensions: list[int]) -> list:
            matches = [p for p in model.parameters if p.name == name]
            variables = [v for v in model.variables if v.name == name]
            if (
                len(variables) != 1
                or variables[0].dimensions != dimensions
                or len(matches) != 1
            ):
                raise ValueError(
                    f"Expected one {name} declaration of shape {dimensions}"
                )
            value = matches[0].value
            if not isinstance(value, list):
                raise ValueError(f"Expected a tensor for {name}")
            return value

        first, second = parameter("A", [2, 2])
        top, bottom = parameter("B", [2, 2, 2])
        a, b = top
        c, d = bottom
        channel = cls(
            (_pair(first), _pair(second)),
            ((_pair(a), _pair(b)), (_pair(c), _pair(d))),
            _pair(parameter("D", [2, 1])),
        )
        _unit(channel.prior)
        for state in (0, 1):
            column = (channel.likelihood[0][state], channel.likelihood[1][state])
            _unit(column)
            if min(column) == 0 or channel.prior[state] == 0:
                raise ValueError(
                    "The graphical example requires a positive likelihood and prior"
                )
            for action in (0, 1):
                _unit(
                    (
                        channel.transitions[0][state][action],
                        channel.transitions[1][state][action],
                    )
                )
        return channel

    def joint(self, observation: int) -> Pair:
        """Joint masses for the two states and one observation."""
        a, b = self.likelihood[observation]
        return self.prior[0] * a, self.prior[1] * b

    def evidence(self, observation: int) -> float:
        return fsum(self.joint(observation))

    def posterior(self, observation: int) -> Pair:
        a, b = self.joint(observation)
        z = a + b
        return a / z, b / z

    def free_energy(self, x: float, observation: int) -> float:
        """Sum q(s) log(q(s) / p(s,o)) for q = (x, 1 - x)."""
        return fsum(
            q * log(q / p)
            for q, p in zip(_binary(x), self.joint(observation), strict=True)
            if q
        )

    def information(self, x: float) -> float:
        """I(S;O) from the output entropy minus the expected column entropy."""
        p, q = _binary(x)
        a, b = self.likelihood[0]
        return entropy(p * a + q * b) - p * entropy(a) - q * entropy(b)

    def gain(self, observation: int) -> float:
        """Posterior-to-prior relative entropy for one observation."""
        return fsum(
            q * log(q / d)
            for q, d in zip(self.posterior(observation), self.prior, strict=True)
        )


@dataclass(frozen=True)
class Oscillator:
    """Passive three-coordinate model for the Gaussian and observability plates."""

    F: Array
    H: Array
    Q: Array
    R: Array
    prior_mean: Array
    prior_cov: Array
    steps: int

    @property
    def contrast(self) -> Array:
        """Difference in position, velocity and bias hidden from one readout."""
        return np.array([-1.0, -0.5, 1.0])

    @classmethod
    def read(cls, path: Path) -> Oscillator:
        result = GNNParsingSystem().parse_file(path)
        if not result.success or result.model is None:
            raise ValueError(f"Could not parse {path}: {result.errors}")
        model = result.model

        def tensor(key: str, *shape: int) -> Array:
            dims = [v.dimensions for v in model.variables if v.name == key]
            values = [p.value for p in model.parameters if p.name == key]
            if dims != [list(shape)] or len(values) != 1:
                raise ValueError(f"Expected one {key} declaration of shape {shape}")
            matrix = np.asarray(values[0], dtype=np.float64)
            if matrix.shape != shape or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid values for {key}")
            if key in ("Q", "R", "prior_cov") and (
                not np.array_equal(matrix, matrix.T)
                or np.linalg.eigvalsh(matrix).min() <= 0
            ):
                raise ValueError(
                    f"{key} must be symmetric positive definite for this example"
                )
            return matrix

        (steps,) = [p.value for p in model.parameters if p.name == "num_timesteps"]
        if not isinstance(steps, int) or steps < 2:
            raise ValueError("Observability comparison requires at least two samples")
        m = cls(
            tensor("F", 3, 3),
            tensor("H", 2, 3),
            tensor("Q", 3, 3),
            tensor("R", 2, 2),
            tensor("prior_mean", 3),
            tensor("prior_cov", 3, 3),
            steps,
        )
        if (
            np.linalg.matrix_rank(m.H) != 2
            or np.any(m.H @ m.contrast)
            or np.linalg.matrix_rank(np.vstack((m.H, m.H @ m.F))) != 3
        ):
            raise ValueError("Review the hidden contrast and two-sample rank claim")
        return m

    def condition(self, reading: Array) -> tuple[Array, Array]:
        """Update the initial marginal directly, before any state transition."""
        if reading.shape != (2,) or not np.isfinite(reading).all():
            raise ValueError("Expected a finite pair of sensor values")
        P = self.prior_cov
        S = self.H @ P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ P).T
        residual = np.eye(3) - K @ self.H
        return (
            self.prior_mean + K @ (reading - self.H @ self.prior_mean),
            residual @ P @ residual.T + K @ self.R @ K.T,
        )

    def responses(self) -> Array:
        """Difference in expected readouts from two initial means, no sampled noise."""
        d = self.contrast
        trajectory = []
        for _ in range(self.steps):
            trajectory.append(self.H @ d)
            d = self.F @ d
        return np.stack(trajectory)
