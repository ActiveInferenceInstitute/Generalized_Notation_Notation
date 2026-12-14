"""Forecast a Gaussian signal's sign and link state after two clocked reports.

The continuous signal and binary delivery link are independent, stationary
Markov processes. Reports couple their posteriors. See the derivation and
the finite projection in docs/gnn/advanced/clocked_detector.md.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from numbers import Real
from typing import Literal, get_args

Record = Literal["idle", "erased", "outage", "alarm", "silence"]
Law = Literal["exact", "sign_chain"]
_BINARY = (True, False)
_TRIPLES = tuple(itertools.product(_BINARY, _BINARY, _BINARY))


@dataclass(frozen=True)
class Forecast:
    """Mass of the records and posterior (+ up, + down, - up, - down)."""

    evidence: float
    posterior: tuple[float, float, float, float]

    @property
    def alarm(self) -> float:
        """Probability of a transmitted alarm if polled at the query time."""
        return self.posterior[0]

    @property
    def positive(self) -> float:
        """Probability that the signal at the query time is positive."""
        return self.posterior[0] + self.posterior[1]

    @property
    def online(self) -> float:
        """Probability that the link at the query time is available."""
        return self.posterior[0] + self.posterior[2]


def _finite(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError("inputs must be finite real numbers")
    return float(value)


def _compatible(record: Record, positive: bool, online: bool) -> bool:
    if record in ("idle", "erased"):
        return True
    if record == "outage":
        return not online
    return (record == "alarm") == (positive and online)


def _flip(decay: float) -> float:
    """P(signs differ), retaining small angles even if exp(-decay) rounds to 1."""
    return math.atan2(math.sqrt(-math.expm1(-2 * decay)), math.exp(-decay)) / math.pi


def _sign_mass(
    signs: tuple[bool, bool, bool], flips: tuple[float, float, float], law: Law
) -> float:
    first, middle, last = signs
    left, right, whole = flips
    if law == "sign_chain":
        return (
            0.5
            * (left if first != middle else 1 - left)
            * (right if middle != last else 1 - right)
        )
    # Reflection symmetry splits each pattern and its complement equally.
    # A nonconstant pattern has two disagreements. Sum those two flip
    # probabilities and subtract the third to isolate the desired pattern.
    if first == middle == last:
        return math.fsum((2, -left, -right, -whole)) / 4
    return (
        math.fsum(
            (
                left if first != middle else -left,
                right if middle != last else -right,
                whole if first != last else -whole,
            )
        )
        / 4
    )


@dataclass(frozen=True)
class ClockedDetector:
    """Unit-variance OU signal, independent binary link, zero threshold.

    signal_rate and link_rate are positive correlation decay rates in the
    same inverse time unit. availability is the stationary online probability.
    Link transitions continue through idle and erased slots.
    """

    signal_rate: float
    link_rate: float
    availability: float

    def __post_init__(self) -> None:
        if _finite(self.signal_rate) <= 0 or _finite(self.link_rate) <= 0:
            raise ValueError("correlation decay rates must be positive")
        if not 0 <= _finite(self.availability) <= 1:
            raise ValueError("availability must lie in [0, 1]")

    def _link_mass(
        self, links: tuple[bool, bool, bool], gaps: tuple[float, float]
    ) -> float:
        prior = (1 - self.availability, self.availability)
        mass = prior[links[0]]
        for old, new, gap in zip(links[:2], links[1:], gaps, strict=True):
            # With probability exp(-rate * gap), keep the old state.
            # Otherwise draw from stationarity. expm1 resolves short outages.
            mass *= prior[new] * -math.expm1(-self.link_rate * gap) + (
                math.exp(-self.link_rate * gap) if old == new else 0.0
            )
        return mass

    def forecast(
        self,
        times: tuple[float, float, float],
        reports: tuple[Record, Record],
        *,
        law: Law = "exact",
    ) -> Forecast:
        """Condition on two records, then predict at a strictly later time.

        An idle slot has no trial. An erased record was masked independently
        of both processes. A diagnosed outage reveals a down link. In the
        binary alarm/silence protocol, silence includes undiagnosed outages.
        The optional sign_chain comparator discards memory after the first gap.
        """
        if len(times) != 3:
            raise ValueError("supply two record times and one forecast time")
        start, middle, end = map(_finite, times)
        if not start < middle < end:
            raise ValueError("clock times must increase strictly")
        if len(reports) != 2 or any(r not in get_args(Record) for r in reports):
            raise ValueError("supply two supported records")
        if law not in get_args(Law):
            raise ValueError("unsupported sign law")
        gaps = (middle - start, end - middle)
        flips = (
            _flip(self.signal_rate * gaps[0]),
            _flip(self.signal_rate * gaps[1]),
            _flip(self.signal_rate * (end - start)),
        )
        weights = [[], [], [], []]  # type: list[list[float]]
        link_masses = [(links, self._link_mass(links, gaps)) for links in _TRIPLES]
        for signs in _TRIPLES:
            mass = _sign_mass(signs, flips, law)
            for links, probability in link_masses:
                if _compatible(reports[0], signs[0], links[0]) and _compatible(
                    reports[1], signs[1], links[1]
                ):
                    index = 2 * int(not signs[2]) + int(not links[2])
                    weights[index].append(mass * probability)
        total = [math.fsum(terms) for terms in weights]
        evidence = math.fsum(total)
        if evidence == 0:
            raise ValueError(
                "records are impossible or have unrepresentably small mass"
            )
        a, b, c, d = (v / evidence for v in total)
        return Forecast(evidence, (a, b, c, d))


@dataclass(frozen=True)
class ReadoutComparison:
    """Compare a perfect bypass with the normal link for a sign inference task.

    Cost is minus the log prior odds of the bypass. The policy precision
    is one and all log quantities are in nats.
    """

    missed_positive: float
    information_gain: float
    cost: float

    def log_odds(self, alarm_log_preference: float) -> float:
        """Log posterior odds of bypass versus link, positive for bypass."""
        return math.fsum(
            (
                self.information_gain,
                self.missed_positive * _finite(alarm_log_preference),
                -self.cost,
            )
        )

    @property
    def threshold(self) -> float | None:
        """Alarm log preference at indifference, or None for no unique crossing."""
        if not self.missed_positive:
            return None
        return (self.cost - self.information_gain) / self.missed_positive


def _entropy_term(x: float, y: float) -> float:
    """Evaluate x log((x + y)/x), including zeros and very small x."""
    if not x:
        return 0.0
    if x < y:
        return x * (math.log(x + y) - math.log(x))
    return x * math.log1p(y / x)


def compare_sign_readouts(forecast: Forecast, *, cost: float) -> ReadoutComparison:
    """Marginalize the link, then compare policies for learning the sign.

    Both readouts share the same forecast and preferences over the same two
    reports. An ordinary alarm reveals a positive sign. Only ordinary silence
    leaves the sign uncertain. The bypass therefore gains exactly the
    probability-weighted entropy of the two ways to be silent.
    """
    charge = _finite(cost)
    if charge < 0:
        raise ValueError("the bypass cost must be nonnegative")
    masses = tuple(map(_finite, forecast.posterior))
    if (
        len(masses) != 4
        or min(masses) < 0
        or not math.isclose(math.fsum(masses), 1, abs_tol=1e-12, rel_tol=0)
    ):
        raise ValueError("forecast must contain four nonnegative masses summing to one")
    _, missed, neg_online, neg_offline = masses
    negative = neg_online + neg_offline
    gain = _entropy_term(missed, negative) + _entropy_term(negative, missed)
    return ReadoutComparison(missed, gain, charge)
