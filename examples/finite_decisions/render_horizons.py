"""Draw the exact classification-risk curves from the parsed GNN model."""

import argparse
from pathlib import Path

from check import read_experiment, repeated_risk, reported_channel
from matplotlib import rc_context
from matplotlib.figure import Figure


def render(path: Path) -> None:
    prior, fine, reporter = read_experiment()
    merged = reported_channel(reporter, fine)
    horizons = range(9)
    fresh = [float(repeated_risk(prior, fine, n)) for n in horizons]
    coarse = [float(repeated_risk(prior, merged, n)) for n in horizons]
    copied = [fresh[0]] + [fresh[1]] * (len(horizons) - 1)
    with rc_context({"svg.hashsalt": "gnn-finite-horizon", "svg.fonttype": "none"}):
        fig = Figure(figsize=(7.1, 3.9), layout="constrained")
        ax = fig.subplots()
        ax.plot(
            horizons, copied, "s--", label="Copied first reading", color="#96562d", lw=2
        )
        ax.plot(
            horizons, coarse, "^:", label="Fresh merged reports", color="#614c93", lw=2
        )
        ax.plot(
            horizons, fresh, "o-", label="Fresh sensor readings", color="#166b68", lw=2
        )
        ax.set_yscale("log", base=2)
        ax.set_yticks(
            [2**-k for k in (1, 3, 5, 7, 9)], ["1/2", "1/8", "1/32", "1/128", "1/512"]
        )
        ax.set_xticks(list(horizons))
        ax.set_xlabel("Number of readings of the same hidden class")
        ax.set_ylabel("Probability of a wrong guess")
        ax.set_title("How much does another reading help?", loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(
            path,
            format="svg",
            metadata={
                "Date": None,
                "Title": "Fresh and copied readings of the same class",
            },
        )
        path.write_text(
            "\n".join(
                line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
