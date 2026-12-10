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

from collections.abc import Sequence
from fractions import Fraction
from math import lcm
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


def main() -> None:
    """Report the exact expected errors for fine, merged and paired observations."""
    prior, sensor, reporter = read_experiment()
    fine = [[p * mass for p, mass in zip(row, prior, strict=True)] for row in sensor]
    merged = [
        [
            sum(k * mass for k, mass in zip(row, column, strict=True))
            for column in zip(*fine, strict=True)
        ]
        for row in reporter
    ]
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
    main()
