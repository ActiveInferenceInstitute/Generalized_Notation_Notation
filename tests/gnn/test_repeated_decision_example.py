"""Check the pair semantics of the worked GNN sensor model."""

import runpy
from fractions import Fraction
from itertools import product
from math import comb, prod
from pathlib import Path

import pytest


def test_paired_readings_preserve_marginals_and_match_every_guessing_rule():
    example = Path(__file__).resolve().parents[2] / "examples/finite_decisions/check.py"
    api = runpy.run_path(str(example))
    prior, sensor, _ = api["read_experiment"]()
    n = len(sensor)
    independent, copied = api["paired_tables"](prior, sensor)
    for table, expected in (
        (independent, Fraction(11, 128)),
        (copied, Fraction(3, 16)),
    ):
        for i, row in enumerate(sensor):
            for s, p in enumerate(prior):
                mass = p * row[s]
                assert sum(table[i * n + j][s] for j in range(n)) == mass
                assert sum(table[j * n + i][s] for j in range(n)) == mass
        errors = (
            sum(row[1 - guess] for row, guess in zip(table, rule, strict=True))
            for rule in product((0, 1), repeat=n * n)
        )
        assert min(errors) == expected == api["zero_one_risk"](table)
    assert all(
        sum(copied[n * i + j]) == 0 for i in range(n) for j in range(n) if i != j
    )
    assert independent[3] == [Fraction(12, 128), Fraction(3, 128)]


def test_count_compression_matches_ordered_histories_and_closed_form():
    example = Path(__file__).resolve().parents[2] / "examples/finite_decisions/check.py"
    api = runpy.run_path(str(example))
    prior, fine, reporter = api["read_experiment"]()
    merged = api["reported_channel"](reporter, fine)
    for n in range(7):
        counts = dict(api["count_vectors"](n, len(fine)))
        assert len(counts) == comb(n + 2, 2)
        assert sum(counts.values()) == 3**n
        for channel in (fine, merged):
            ordered = (
                [p * prod(channel[o][s] for o in history) for s, p in enumerate(prior)]
                for history in product(range(len(channel)), repeat=n)
            )
            assert api["repeated_risk"](prior, channel, n) == sum(
                min(row) for row in ordered
            )
        assert api["repeated_risk"](prior, merged, n) == Fraction(1, 2 ** (n + 1))
    assert api["repeated_risk"](prior, fine, 8) == Fraction(47879, 33554432)
    with pytest.raises(ValueError, match="nonnegative"):
        api["repeated_risk"](prior, fine, -1)


def test_stopping_rule_matches_exhaustive_two_reading_decision_trees():
    example = Path(__file__).resolve().parents[2] / "examples/finite_decisions/check.py"
    api = runpy.run_path(str(example))
    prior, sensor, _ = api["read_experiment"]()
    # After each first reading, a plan either guesses now or buys a second
    # reading and specifies three terminal guesses. The 10^3 policies that
    # start by buying, plus two immediate guesses, exhaust this horizon.
    branches = []
    for first in sensor:
        joint = [w * x for w, x in zip(prior, first, strict=True)]
        choices = [(joint[1], 0), (joint[0], 0)]
        for guesses in product((0, 1), repeat=len(sensor)):
            error = sum(
                joint[1 - g] * row[1 - g]
                for row, g in zip(sensor, guesses, strict=True)
            )
            choices.append((error, sum(joint)))
        branches.append(choices)
    plans = [(prior[0], 0), (prior[1], 0)]
    plans.extend(
        (sum(error for error, _ in tree), 1 + sum(draws for _, draws in tree))
        for tree in product(*branches)
    )
    assert len(plans) == 1002
    for fee in map(Fraction, ("0", "1/14", "1/8", "9/40", "1/4", "5/16", "1")):
        policy = api["stopping_policy"](prior, sensor, 2, fee)
        root = policy[(0, 0, 0)]
        best = min((error + fee * draws, draws) for error, draws in plans)
        assert (root.loss(fee), root.expected_reads) == best
    fee = Fraction(1, 8)
    policy = api["stopping_policy"](prior, sensor, 2, fee)
    root = policy[(0, 0, 0)]
    assert (root.error, root.expected_reads, root.loss(fee)) == (
        Fraction(15, 128),
        Fraction(21, 16),
        Fraction(9, 32),
    )
    assert [policy[state].action for state in ((1, 0, 0), (0, 1, 0), (0, 0, 1))] == [
        "guess 0",
        "read",
        "guess 1",
    ]
    assert api["stopping_policy"](prior, sensor, 0, fee)[(0, 0, 0)].loss(
        fee
    ) == Fraction(1, 2)
    # An impossible observation has no posterior state.
    assert (0, 0, 1) not in api["stopping_policy"](
        [Fraction(1), Fraction(0)], sensor, 1, fee
    )
