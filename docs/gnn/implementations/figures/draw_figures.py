#!/usr/bin/env python3
"""Draw the two figures that explain the two-state example.

``connections_two_state.png`` shows the ``Connections`` section of
``input/gnn_files/discrete/two_state_bistable.md`` beside the graph it describes.
``filtering_and_smoothing.png`` compares filtering and smoothing beliefs for the
same model, the same observations and action 0 at every step.

Run from the repository root:
    uv run --frozen --no-sync python docs/gnn/implementations/figures/draw_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
RED, INK, GRAY, GRID = "#C8102E", "#1A1A1A", "#5E5E5E", "#E4E4E4"

LIKELIHOOD = np.array([[0.8, 0.2], [0.2, 0.8]])
PUSH_LEFT = np.array([[0.8, 0.3], [0.2, 0.7]])
PRIOR = np.array([0.5, 0.5])

# Observations and P(right) from the THRML program that GNN 2026.12.16 wrote
# for this model, run on 24 December 2026 with 2,048 samples and seed 0.
OBSERVATIONS = [0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
THRML_RIGHT = [
    0.3301,
    0.5889,
    0.4082,
    0.8271,
    0.9131,
    0.9302,
    0.9077,
    0.7842,
    0.1938,
    0.0654,
    0.0649,
    0.1558,
    0.728,
    0.8271,
    0.7451,
    0.1606,
    0.0562,
    0.0381,
    0.0425,
    0.0688,
]

CONNECTIONS = [
    "D>s",
    "s-A",
    "A-o",
    "s>s_prime",
    "s-B",
    "C>G",
    "E>π",
    "G>π",
    "π>u",
    "B>u",
    "u>s_prime",
]


def draw_connections() -> Figure:
    """Draw the declared connections beside the graph they describe."""
    fig = plt.figure(figsize=(12, 6.1), dpi=160, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.1)
    ax.axis("off")
    for x, title in ((0.45, "What you write"), (4.3, "What it means")):
        ax.text(x, 5.62, title, fontsize=15, weight="bold", color=INK, va="center")
    ax.add_patch(
        FancyBboxPatch(
            (0.45, 0.75),
            2.75,
            4.45,
            boxstyle="round,pad=0,rounding_size=.12",
            fc="#F1F1F1",
            ec="none",
        )
    )
    for row, line in enumerate(["## Connections", *CONNECTIONS]):
        ax.text(
            0.7,
            4.9 - row * 0.355,
            line,
            family="DejaVu Sans Mono",
            fontsize=12.5,
            color=RED if row == 0 else INK,
            va="center",
        )

    at = {
        "D": (4.75, 3.15),
        "s": (6.35, 3.15),
        "s_prime": (9.55, 3.15),
        "A": (6.35, 2.05),
        "o": (6.35, 0.95),
        "B": (7.95, 3.15),
        "u": (7.95, 4.35),
        "π": (9.55, 4.35),
        "G": (11.1, 4.35),
        "C": (11.1, 3.15),
        "E": (9.55, 5.42),
    }
    circles = {
        "s": (RED, RED, "white"),
        "s_prime": (RED, RED, "white"),
        "o": ("#BDBDBD", INK, INK),
        "u": ("white", INK, INK),
        "π": ("white", INK, INK),
        "G": ("white", INK, INK),
    }
    for name, (x, y) in at.items():
        color = "white"
        if name in circles:
            fill, edge, color = circles[name]
            ax.add_patch(Circle((x, y), 0.36, fc=fill, ec=edge, lw=1.6, zorder=3))
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (x - 0.3, y - 0.3),
                    0.6,
                    0.6,
                    boxstyle="round,pad=0,rounding_size=.06",
                    fc=INK,
                    ec=INK,
                    zorder=3,
                )
            )
        label = "s′" if name == "s_prime" else name
        ax.text(
            x, y, label, ha="center", va="center", fontsize=15, color=color, zorder=4
        )
    for line in CONNECTIONS:
        directed = ">" in line
        source, target = line.split(">" if directed else "-")
        bend = 0.42 if (source, target) == ("s", "s_prime") else 0
        ax.add_patch(
            FancyArrowPatch(
                at[source],
                at[target],
                arrowstyle="-|>" if directed else "-",
                mutation_scale=16,
                shrinkA=30,
                shrinkB=31,
                lw=1.6,
                color=INK,
                connectionstyle=f"arc3,rad={bend}",
                zorder=2,
            )
        )
    for x, y, note, align in (
        (4.75, 2.62, "belief before\nthe first reading", "center"),
        (6.35, 3.82, "hidden state\nnow", "center"),
        (6.85, 2.05, "how readings depend\non the state", "left"),
        (6.85, 0.95, "reading", "left"),
        (9.72, 2.5, "hidden state\nnext", "center"),
        (7.42, 4.35, "action", "right"),
        (9.12, 4.78, "plan", "center"),
        (11.1, 4.92, "score", "center"),
        (11.1, 2.62, "preferences", "center"),
        (9.98, 5.42, "habits", "left"),
        (8.36, 3.15, "effect of\nactions", "left"),
    ):
        ax.text(
            x, y, note, fontsize=11, color=GRAY, ha=align, va="center", linespacing=1.25
        )
    return fig


def filter_and_smooth(observations: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the filtering and smoothing beliefs, one row for each step."""
    steps = len(observations)
    forward = np.zeros((steps, 2))
    belief = PRIOR
    for step, seen in enumerate(observations):
        predicted = belief if step == 0 else PUSH_LEFT @ belief
        belief = LIKELIHOOD[seen] * predicted
        belief = belief / belief.sum()
        forward[step] = belief
    backward = np.ones((steps, 2))
    for step in range(steps - 2, -1, -1):
        message = PUSH_LEFT.T @ (
            LIKELIHOOD[observations[step + 1]] * backward[step + 1]
        )
        backward[step] = message / message.sum()
    smooth = forward * backward
    return forward, smooth / smooth.sum(axis=1, keepdims=True)


def draw_filtering_and_smoothing() -> Figure:
    """Plot both beliefs with the THRML estimates and the observations."""
    forward, smooth = filter_and_smooth(OBSERVATIONS)
    steps = np.arange(1, len(OBSERVATIONS) + 1)
    fig = plt.figure(figsize=(12, 5.6), dpi=160, facecolor="white")
    ax: Axes = fig.add_axes((0.075, 0.235, 0.70, 0.60))
    ax.plot(steps, forward[:, 1], color=INK, lw=2, zorder=3)
    ax.plot(steps, smooth[:, 1], color=RED, lw=2, zorder=4)
    ax.scatter(steps, THRML_RIGHT, s=70, color=RED, edgecolor="white", lw=1.6, zorder=5)
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.tick_params(length=0, labelsize=11.5, labelcolor=GRAY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    fig.text(
        0.075,
        0.935,
        "Two correct answers from the same model and the same readings",
        fontsize=16,
        weight="bold",
        color=INK,
        va="center",
    )
    fig.text(
        0.075,
        0.875,
        "Belief that the hidden state is “right”, at each step",
        fontsize=12,
        color=GRAY,
        va="center",
    )
    strip = fig.add_axes((0.075, 0.105, 0.70, 0.055))
    strip.set_xlim(0.5, 20.5)
    strip.set_ylim(0, 1)
    strip.axis("off")
    for step, seen in zip(steps, OBSERVATIONS, strict=True):
        strip.text(
            step,
            0.5,
            "R" if seen else "L",
            ha="center",
            va="center",
            fontsize=11.5,
            color="white" if seen else INK,
            bbox={
                "boxstyle": "round,pad=.28",
                "fc": INK if seen else "white",
                "ec": INK,
                "lw": 1.2,
            },
        )
    fig.text(
        0.79,
        0.133,
        "The reading at each step,\nleft or right",
        fontsize=11.5,
        color=GRAY,
        va="center",
        linespacing=1.3,
    )
    for y, color, name, note in (
        (0.765, INK, "Filtering", "Uses the readings\nup to that step"),
        (
            0.555,
            RED,
            "Smoothing",
            "Uses all 20 readings.\nDots are the answer\nfrom the THRML program",
        ),
    ):
        key = fig.add_axes((0.79, y - 0.012, 0.03, 0.024))
        key.axis("off")
        key.set_xlim(0, 1)
        key.set_ylim(0, 1)
        key.plot([0, 1], [0.5, 0.5], color=color, lw=2)
        if color == RED:
            key.scatter([0.5], [0.5], s=70, color=color, edgecolor="white", zorder=3)
        fig.text(0.828, y, name, fontsize=12.5, weight="bold", color=INK, va="center")
        fig.text(
            0.828,
            y - 0.036,
            note,
            fontsize=11.5,
            color=GRAY,
            va="top",
            linespacing=1.35,
        )
    return fig


def main() -> None:
    """Write both figures beside this script."""
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    draw_connections().savefig(HERE / "connections_two_state.png")
    draw_filtering_and_smoothing().savefig(HERE / "filtering_and_smoothing.png")


if __name__ == "__main__":
    main()
