"""Draw the exact classification-risk curves from the parsed GNN model."""

import argparse
from fractions import Fraction
from pathlib import Path

from check import read_experiment, repeated_risk, reported_channel, stopping_policy
from matplotlib import rc_context
from matplotlib.figure import Figure


def save_svg(fig: Figure, path: Path, title: str) -> None:
    fig.savefig(path, format="svg", metadata={"Date": None, "Title": title})
    path.write_text(
        "\n".join(
            line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )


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
        save_svg(fig, path, "Fresh and copied readings of the same class")


def render_stopping(path: Path) -> None:
    prior, sensor, _ = read_experiment()
    last = stopping_policy(prior, sensor, 1, Fraction(0))
    extra = stopping_policy(prior, sensor, 2, Fraction(0))
    states = [
        tuple(int(i == j) for j in range(len(sensor))) for i in range(len(sensor))
    ]
    values = [last[state].error - extra[state].error for state in states]
    price = Fraction(1, 8)
    with rc_context({"svg.hashsalt": "gnn-paid-reading", "svg.fonttype": "none"}):
        fig = Figure(figsize=(7.1, 3.0), layout="constrained")
        ax = fig.subplots()
        for i, value in enumerate(values):
            color = "#166b68" if value > price else "#667780"
            ax.plot([0, float(value)], [i, i], lw=7, color=color, solid_capstyle="butt")
            ax.plot(float(value), i, "o", color=color)
            ax.annotate(
                str(value),
                (float(value), i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=color,
            )
        ax.axvline(
            float(price),
            ls="--",
            color="#8b4a2a",
            label="Price of another reading = 1/8",
        )
        ax.set_yticks(
            range(len(sensor)), [f"First reading {i}" for i in range(len(sensor))]
        )
        ax.set_ylim(len(sensor) - 0.45, -0.55)
        ax.set_xlim(-0.004, 0.28)
        ax.set_xticks(
            [0, 1 / 16, 1 / 8, 3 / 16, 1 / 4], ["0", "1/16", "1/8", "3/16", "1/4"]
        )
        ax.set_xlabel("Conditional error reduction from one more reading")
        ax.set_title(
            "Only reading 1 justifies the second purchase", loc="left", weight="bold"
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower right", frameon=False)
        save_svg(fig, path, "Break-even prices for a second reading")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stopping", action="store_true", help="draw the two-reading stopping decision"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (render_stopping if args.stopping else render)(args.output)
