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
