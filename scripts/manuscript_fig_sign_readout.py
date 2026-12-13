"""Plot the preference reversal after an alarm followed by silence."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gnn.analysis.clocked_detector import ClockedDetector, compare_sign_readouts
from gnn.parsers import MarkdownGNNParser

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "docs/gnn/advanced/clocked_projection.md"
OUTPUT = ROOT / "output/figures/gnn_atlas_readout.png"


def main() -> None:
    parsed = MarkdownGNNParser().parse_string(MODEL.read_text(encoding="utf-8"))
    if not parsed.success:
        raise ValueError(parsed.errors)
    clock = json.loads(parsed.model.extensions["X-GNN-ClockedDetector"])
    beta = math.log(2)
    detector = ClockedDetector(
        beta / clock["signal_half_life"],
        beta / clock["link_half_life"],
        clock["availability"],
    )
    x = np.linspace(0.60, 0.78)
    red, black = "#ad1629", "#161616"
    fig = plt.figure(figsize=(10.6, 4.85), facecolor="white")
    fig.text(
        0.055,
        0.91,
        "The same reports can lead to different choices",
        fontsize=18,
        fontweight="bold",
        color=black,
    )
    fig.text(
        0.055,
        0.84,
        "Alarm, then silence  /  Bypass penalty ½ nat  /  Unit policy precision",
        fontsize=11,
        color="#444444",
    )
    ax = fig.add_axes((0.105, 0.185, 0.53, 0.57))
    ax.set(
        xlim=(0.6, 0.78),
        ylim=(-21, 21),
        xticks=np.arange(0.6, 0.781, 0.03),
        yticks=[-20, -10, 0, 10, 20],
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=10)
    ax.set_ylabel("Bypass log odds (millinats)", labelpad=9)
    ax.set_xlabel("Alarm log preference (nats)", labelpad=9)
    ax.grid(axis="y", color="#e2e2e2")
    ax.axhline(0, color="#757575", lw=1)
    ax.axvline(beta, color="#757575", lw=1.2, ls=":")
    fig.text(0.69, 0.72, "At twice the alarm weight", fontsize=11.5, weight="bold")
    for i, (law, label, color, style, choice) in enumerate(
        [
            ("exact", "Continuous signal", red, "-", "Bypass"),
            ("sign_chain", "Sign chain", black, "--", "Ordinary link"),
        ]
    ):
        forecast = detector.forecast(
            tuple(clock["times"]), ("alarm", "silence"), law=law
        )
        score = compare_sign_readouts(forecast, cost=0.5)
        y = 1000 * score.log_odds(beta)
        if score.threshold is None or y * (1 - 2 * i) <= 0:
            raise ValueError("The example no longer demonstrates a preference reversal")
        ax.plot(
            x,
            [1000 * score.log_odds(v) for v in x],
            color=color,
            linestyle=style,
            lw=2.5,
        )
        ax.scatter(
            score.threshold,
            0,
            s=49,
            edgecolor=color,
            facecolor="white",
            lw=1.8,
            zorder=4,
        )
        ax.scatter(beta, y, s=66, color=color, edgecolor="white", lw=1, zorder=5)
        y0 = 0.61 - i * 0.26
        fig.text(0.69, y0, label, fontsize=12, weight="bold", color=color)
        fig.text(
            0.69,
            y0 - 0.066,
            f"{choice}   ({y:+.2f} millinats)",
            fontsize=11,
            color=color,
        )
        fig.text(
            0.69, y0 - 0.126, f"Indifference at {score.threshold:.4f} nats", fontsize=10
        )
    fig.savefig(OUTPUT, dpi=220)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
