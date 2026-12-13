"""Enumerate the six-state example and compare two ways to choose a first action.

This is a worked calculation for tests/export/factored_example.json. It uses
only the standard library. The recorded consumer uses unit precision.
"""

from __future__ import annotations

import hashlib
import json
import math
from itertools import product
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / "tests/export/factored_example.json"
SOURCE_SHA256 = "8ac3cac866f933218418186ac404e152696ee5a2a60a352817ac868403326c99"
STATES = list(product(range(2), range(3)))
REPORTS = list(product(range(2), range(4)))


def study() -> dict:
    """Compare the observed update, prospective costs and plan probabilities."""
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The worked example needs its reviewed factored source")
    model = json.loads(raw)
    position, season = model["modalities"]
    move, clock = model["transitions"]

    def probability(state: tuple[int, int], report: tuple[int, int]) -> float:
        west_east, phase = state
        i, j = report
        return (
            position["likelihood"][i][west_east]
            * season["likelihood"][j][phase][west_east]
        )

    def successor(state: tuple[int, int], action: list[int]) -> tuple[int, int]:
        location, phase = state
        # The two tensors store the present factors in different orders.
        location_next = next(
            x
            for x, row in enumerate(move["probabilities"])
            if row[phase][location][action[0]] == 1
        )
        phase_next = next(
            x
            for x, row in enumerate(clock["probabilities"])
            if row[phase][action[1]] == 1
        )
        return (location_next, phase_next)

    def utility(report: tuple[int, int]) -> float:
        return position["preferences"][report[0]] + season["preferences"][report[1]]

    joint = [
        mass * probability(state, (0, 2))
        for state, mass in zip(STATES, model["initial_joint"], strict=True)
    ]
    evidence = math.fsum(joint)
    posterior = [value / evidence for value in joint]

    def score(plan: list[list[int]]) -> tuple[float, float]:
        # Each start state determines both future states under this plan.
        first = [successor(state, plan[0]) for state in STATES]
        second = [successor(state, plan[1]) for state in first]
        terms = []
        pairs = {}
        for y, z in product(REPORTS, repeat=2):
            conditional = [
                probability(a, y) * probability(b, z)
                for a, b in zip(first, second, strict=True)
            ]
            masses = [q * p for q, p in zip(posterior, conditional, strict=True)]
            marginal = math.fsum(masses)
            pairs[y, z] = marginal
            for mass, p in zip(masses, conditional, strict=True):
                if mass > 0:
                    terms.append(
                        -mass * (utility(y) + utility(z) + math.log(p / marginal))
                    )
        left = {y: math.fsum(pairs[y, z] for z in REPORTS) for y in REPORTS}
        right = {z: math.fsum(pairs[y, z] for y in REPORTS) for z in REPORTS}
        shared = math.fsum(
            p * math.log(p / (left[y] * right[z]))
            for (y, z), p in pairs.items()
            if p > 0
        )
        return math.fsum(terms), shared

    costs, shared = zip(*(score(plan) for plan in model["policies"]), strict=True)
    prior = model["policy_prior"]

    def probabilities(precision: float) -> list[float]:
        weights = [
            mass * math.exp(-precision * (cost - min(costs)))
            for mass, cost in zip(prior, costs, strict=True)
        ]
        norm = math.fsum(weights)
        return [weight / norm for weight in weights]

    def decision(precision: float) -> dict:
        q = probabilities(precision)
        return {
            "precision": precision,
            "probabilities": q,
            "most_likely_plan": q.index(max(q)),
            "stay": q[0] + q[1],
        }

    # The guide proves uniqueness for this fixture and brackets both ties.
    plan_tie = math.log(prior[3] / prior[0]) / (costs[3] - costs[0])
    lo, hi = 0.0, plan_tie
    if not decision(lo)["stay"] < 0.5 < decision(hi)["stay"]:
        raise ValueError("The first-action tie is outside the documented interval")
    for _ in range(55):
        mid = (lo + hi) / 2
        if decision(mid)["stay"] < 0.5:
            lo = mid
        else:
            hi = mid

    return {
        "source_sha256": SOURCE_SHA256,
        "evidence": evidence,
        "vfe": -math.log(evidence),
        "costs": list(costs),
        "report_mutual_information": list(shared),
        "unit": decision(1),
        "scaled": decision(24),
        "action_tie": (lo + hi) / 2,
        "plan_tie": plan_tie,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
