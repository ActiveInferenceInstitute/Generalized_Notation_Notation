"""Compare exact classification risks from the GNN specification.

>>> main()
Observation   Joint counts (outcome by class)   Bayes risk
Fine          [[6, 1], [2, 3], [0, 4]]          3/16
Merged        [[8, 4], [0, 4]]                  1/4
Erased        [[8, 8]]                          1/2
Pair of reports        Bayes risk
Independent given s    11/128
Copy of first report   3/16
"""

import argparse
from collections.abc import Iterator, Sequence
from fractions import Fraction
from math import comb, lcm, prod
from pathlib import Path

from gnn.parsers import parse_gnn_file_structured


def check_distribution(masses: Sequence[Fraction]) -> None:
    """Require nonnegative probabilities summing to one."""
    if any(mass < 0 for mass in masses) or sum(masses) != 1:
        raise ValueError(f"Expected a probability distribution, got {masses}")


def read_experiment():
    """Read the prior and the two column-stochastic matrices from the GNN model."""
    path = Path(__file__).with_name("observation_reports.gnn.md")
    parsed = parse_gnn_file_structured(path)
    if not parsed.success or parsed.model is None:
        raise ValueError(f"Could not parse {path.name}: {parsed.errors}")

    values = {parameter.name: parameter.value for parameter in parsed.model.parameters}
    # All entries in this model are integers or binary-exact fractions.
    prior = [Fraction(value) for value in values["D"]]
    sensor = [[Fraction(value) for value in row] for row in values["A"]]
    reporter = [[Fraction(value) for value in row] for row in values["K"]]
    check_distribution(prior)
    for channel in (sensor, reporter):
        for column in zip(*channel, strict=True):
            check_distribution(column)
    return prior, sensor, reporter


def paired_tables(prior, sensor):
    """Return ordered-pair joint masses for fresh draws and for copying a draw.

    Each row has one entry per hidden class. The flattened row index is
    first * number_of_outcomes + second.
    """
    independent, copied = [], []
    for first, a in enumerate(sensor):
        for second, b in enumerate(sensor):
            independent.append([p * x * y for p, x, y in zip(prior, a, b, strict=True)])
            copied.append(
                [p * x if first == second else 0 for p, x in zip(prior, a, strict=True)]
            )
    return independent, copied


def zero_one_risk(table):
    """Expected classification error for a best decision on each observable row."""
    return sum(sum(row) - max(row) for row in table)


def count_vectors(total: int, outcomes: int) -> Iterator[tuple[tuple[int, ...], int]]:
    """Yield outcome counts and the number of ordered histories with those counts."""
    if outcomes == 1:
        yield (total,), 1
        return
    for first in range(total + 1):
        arrangements = comb(total, first)
        for rest, ways in count_vectors(total - first, outcomes - 1):
            yield (first, *rest), arrangements * ways


def repeated_risk(prior, channel, rounds: int) -> Fraction:
    """Exact MAP error of conditionally independent reports of one fixed class."""
    if rounds < 0:
        raise ValueError("rounds must be nonnegative")
    columns = list(zip(*channel, strict=True))
    error = Fraction(0)
    for counts, ways in count_vectors(rounds, len(channel)):
        masses = [
            p * prod(a**k for a, k in zip(column, counts, strict=True))
            for p, column in zip(prior, columns, strict=True)
        ]
        error += ways * (sum(masses) - max(masses))
    return error


def reported_channel(reporter, sensor):
    """Conditional likelihood of a merged report after one draw."""
    return [
        [
            sum(k * a for k, a in zip(row, column, strict=True))
            for column in zip(*sensor, strict=True)
        ]
        for row in reporter
    ]


def main(rounds: int | None = None) -> None:
    """Report the exact expected errors for fine, merged and paired observations."""
    prior, sensor, reporter = read_experiment()
    fine = [[p * mass for p, mass in zip(row, prior, strict=True)] for row in sensor]
    channel = reported_channel(reporter, sensor)
    merged = [[p * mass for p, mass in zip(row, prior, strict=True)] for row in channel]
    if rounds is not None:
        print(f"Readings: {rounds}")
        print(f"Independent fine:   {repeated_risk(prior, sensor, rounds)}")
        print(f"Independent merged: {repeated_risk(prior, channel, rounds)}")
        print(f"Copy of first fine: {zero_one_risk(fine if rounds else [prior])}")
        return
    tables = [("Fine", fine), ("Merged", merged), ("Erased", [prior])]
    tickets = lcm(*(p.denominator for _, table in tables for row in table for p in row))

    print("Observation   Joint counts (outcome by class)   Bayes risk")
    for name, table in tables:
        counts = [[int(mass * tickets) for mass in row] for row in table]
        mistakes = zero_one_risk(counts)
        print(f"{name:14}{str(counts):34}{Fraction(mistakes, tickets)}")
    independent, copied = paired_tables(prior, sensor)
    print("Pair of reports        Bayes risk")
    print(f"Independent given s    {zero_one_risk(independent)}")
    print(f"Copy of first report   {zero_one_risk(copied)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute exact risks for the finite GNN sensor."
    )
    parser.add_argument(
        "--rounds", type=int, help="number of readings of the same hidden class"
    )
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 0:
        parser.error("--rounds must be nonnegative")
    main(args.rounds)
