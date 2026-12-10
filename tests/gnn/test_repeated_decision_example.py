"""Check the pair semantics of the worked GNN sensor model."""

import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path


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
