"""State-space visual introduction. All numerical marks derive from parsed GNN."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from gnn.manuscript.atlas import OSCILLATOR, SOURCE, Array, BinaryChannel, Oscillator

ROOT = Path(__file__).resolve().parents[2]
INK, RED, GRAY, GRID = "#131313", "#b41212", "#555555", "#dddddd"
LIGHT = "#ff5050"
READING = np.array([1.0, -0.5])


def _panel(fig: Figure, height: float) -> Axes:
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 7), ylim=(0, height))
    ax.set_axis_off()
    return ax


def _cover(fig: Figure, binary: BinaryChannel, model: Oscillator) -> None:
    """A time graph with two predictive distributions underneath."""
    fig.set_facecolor("black")
    ax = _panel(fig, 5.45)
    label = dict(color="white", fontsize=11, weight="bold")
    ax.text(0.08, 5.07, "01    LATENT DYNAMICS", **label)
    ax.text(6.90, 5.07, "TIME   →", ha="right", color=LIGHT, fontsize=11, weight="bold")
    for i, x in enumerate((0.82, 3.5, 6.18)):
        ax.add_patch(Circle((x, 4.24), 0.36, fc="black", ec="white", lw=1.8))
        ax.text(
            x,
            4.24,
            rf"$z_{i + 1}$",
            color="white",
            ha="center",
            va="center",
            fontsize=18,
        )
        ax.annotate(
            "",
            (x, 3.14),
            (x, 3.85),
            arrowprops={"arrowstyle": "-|>", "color": LIGHT, "lw": 1.8},
        )
        ax.add_patch(Rectangle((x - 0.36, 2.54), 0.72, 0.57, facecolor="white"))
        ax.text(
            x,
            2.825,
            rf"$y_{i + 1}$",
            color="black",
            ha="center",
            va="center",
            fontsize=17,
        )
        if i < 2:
            ax.annotate(
                "",
                (x + 2.28, 4.24),
                (x + 0.4, 4.24),
                arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.8},
            )
            ax.text(x + 1.34, 4.42, r"$K$", color="white", ha="center", fontsize=13)
    ax.text(4.52, 3.43, "sensor law", color=LIGHT, ha="center", fontsize=11)
    ax.plot([0.08, 6.92], [2.21, 2.21], color=GRAY, lw=1)
    ax.text(0.08, 1.85, "02    PREDICTED READINGS", **label)
    ax.text(0.10, 1.47, "Binary mass", color="white", fontsize=12)
    ax.text(3.76, 1.47, "Gaussian density  /  sensor 1", color="white", fontsize=12)
    for i in (0, 1):
        prob = binary.evidence(i)
        y = 0.96 - 0.51 * i
        ax.text(0.1, y, rf"$o_{i}$", color="white", va="center", fontsize=12)
        ax.add_patch(
            Rectangle(
                (0.5, y - 0.09), 3.5 * prob, 0.18, fc=LIGHT if i == 0 else "white"
            )
        )
        ax.text(
            0.61 + 3.5 * prob, y, f"{prob:.2f}", color="white", va="center", fontsize=11
        )
    mean = (model.H @ model.prior_mean)[0]
    sigma = np.sqrt((model.H @ model.prior_cov @ model.H.T + model.R)[0, 0])
    x = np.linspace(-4, 4, 401)
    density = np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(5.32 + 0.39 * x, 0.37 + 2.6 * density, color="white", lw=2)
    ax.plot([3.76, 6.88], [0.37, 0.37], color=GRAY)
    ax.plot(
        [5.32 + 0.39 * mean] * 2,
        [0.37, 0.37 + 2.6 * density.max()],
        color=LIGHT,
        lw=1.4,
    )
    ax.text(
        5.32 + 0.39 * mean,
        0.08,
        rf"$\mu={mean:.2f}$",
        ha="center",
        color=LIGHT,
        fontsize=11,
    )


def _matrices(fig: Figure, binary: BinaryChannel, model: Oscillator) -> None:
    ax = _panel(fig, 4.65)
    for i, (x, table, title, cols, rows) in enumerate(
        (
            (
                0.03,
                np.array(binary.likelihood),
                "A    /    probability",
                ["state 0", "state 1"],
                ["o₀", "o₁"],
            ),
            (
                3.51,
                model.H,
                "H    /    coefficient",
                ["pos.", "vel.", "bias"],
                ["y₁", "y₂"],
            ),
        )
    ):
        ax.text(x, 4.26, title, weight="bold", color=INK, fontsize=14)
        ax.plot([x, x + 3.39], [4.03, 4.03], color=INK, lw=0.9)
        width = 2.9 / len(cols)
        for j, col in enumerate(cols):
            x0 = x + 0.46 + j * width
            ax.text(x0 + 0.5 * width, 3.59, col, color=GRAY, ha="center", fontsize=11)
            for k, row in enumerate(rows):
                v = table[k, j]
                y = 2.44 - k
                if j == 0:
                    ax.text(x, y + 0.43, row, color=INK, va="center", fontsize=12)
                ax.add_patch(
                    Rectangle(
                        (x0, y),
                        width - 0.04,
                        0.91,
                        fc=RED if j == len(cols) - 1 and v else INK if v else "#eeeeee",
                    )
                )
                ax.text(
                    x0 + 0.5 * width - 0.02,
                    y + 0.45,
                    f"{v:.1f}",
                    color="white" if v else INK,
                    fontsize=15,
                    ha="center",
                    va="center",
                )
        ax.text(
            x,
            0.93,
            ("Fix state 1" if i == 0 else "Increase bias by one unit"),
            weight="bold",
            color=RED,
            fontsize=11,
        )
        ax.text(
            x,
            0.45,
            (
                r"$p(o_0\mid s_1)+p(o_1\mid s_1)=1$"
                if i == 0
                else r"$\Delta\,\mathrm{E}[y]=(1,\ 0.5)^\top$"
            ),
            fontsize=12,
            color=INK,
        )


def _conditioning(fig: Figure, binary: BinaryChannel, model: Oscillator) -> None:
    ax = _panel(fig, 4.65)
    for index, (name, color) in enumerate((("state 0", RED), ("state 1", INK))):
        x = 4.37 + 1.39 * index
        ax.add_patch(Rectangle((x, 4.28), 0.17, 0.17, fc=color))
        ax.text(x + 0.26, 4.36, name, va="center", fontsize=10.5, color=INK)
    ax.text(0.03, 4.28, "Joint mass → posterior", weight="bold", color=INK, fontsize=13)
    for i in (0, 1):
        y = 3.82 - 2 * i
        z = binary.evidence(i)
        ax.text(0.04, y, rf"Reading $o_{i}$", color=INK, fontsize=11, weight="bold")
        ax.text(
            6.94,
            y,
            rf"Divide by $p(o_{i})={z:.2f}$",
            color=RED,
            fontsize=11,
            ha="right",
        )
        for j, values in enumerate((binary.joint(i), binary.posterior(i))):
            left = 1.22
            bottom = y - 0.7 - j * 0.64
            ax.text(
                0.04,
                bottom + 0.25,
                ("Joint", "Posterior")[j],
                va="center",
                color=GRAY,
                fontsize=10,
            )
            ax.add_patch(Rectangle((left, bottom), 5.7, 0.50, fc="#eeeeee"))
            for v, color in zip(values, (RED, INK), strict=True):
                w = v * 5.7
                ax.add_patch(Rectangle((left, bottom), w, 0.50, fc=color))
                ax.text(
                    left + w / 2,
                    bottom + 0.25,
                    f"{v:.2f}".lstrip("0"),
                    color="white",
                    va="center",
                    ha="center",
                    fontsize=8 if w < 0.44 else 11,
                )
                left += w
    ax.text(
        6.94,
        0.09,
        "Each full track represents unit mass",
        ha="right",
        color=GRAY,
        fontsize=10,
    )


def _contour(ax: Axes, mean: Array, cov: Array, color: str, style: str) -> None:
    theta = np.linspace(0, 2 * np.pi, 361)
    idx = [0, 2]
    xy = mean[idx, None] + np.linalg.cholesky(cov[np.ix_(idx, idx)]) @ np.array(
        [np.cos(theta), np.sin(theta)]
    )
    ax.plot(*xy, color=color, lw=2, ls=style)
    ax.scatter(*mean[idx], color=color, s=36, zorder=4)


def _landscape(fig: Figure, binary: BinaryChannel, model: Oscillator) -> None:
    mean, cov = model.condition(READING)
    ax = fig.add_axes(
        (0.115, 0.14, 0.54, 0.79), xlim=(-1.3, 1.55), ylim=(-0.8, 1.35), aspect="equal"
    )
    ax.set_xlabel("Position")
    ax.set_ylabel("Sensor bias")
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    _contour(ax, model.prior_mean, model.prior_cov, INK, "--")
    _contour(ax, mean, cov, RED, "-")
    for j, (title, values, color) in enumerate(
        (("Prior mean", model.prior_mean, INK), ("Updated mean", mean, RED))
    ):
        y = 0.83 - 0.43 * j
        fig.text(0.702, y, title, color=color, weight="bold", fontsize=12)
        for k, name in enumerate(("position", "velocity", "bias")):
            fig.text(0.702, y - 0.095 * (k + 1), name, fontsize=10.5, color=GRAY)
            fig.text(
                0.986,
                y - 0.095 * (k + 1),
                f"{values[k]:+.2f}",
                color=color,
                ha="right",
                fontsize=11,
            )


def _information(fig: Figure, binary: BinaryChannel, model: Oscillator) -> None:
    ax = fig.add_axes((0.13, 0.15, 0.84, 0.69))
    diff = model.responses()
    steps = np.arange(1, model.steps + 1)
    ax.axhline(0, color="#888888", lw=1)
    ax.axvline(2, color=GRAY, ls=":", lw=1)
    for i, color, marker, style in ((1, INK, "s", "--"), (0, RED, "o", "-")):
        ax.plot(
            steps,
            diff[:, i],
            color=color,
            marker=marker,
            ls=style,
            lw=2,
            ms=5,
            label=f"Sensor {i + 1}",
        )
        ax.annotate(
            f"{diff[1, i]:+.2f}",
            (2, diff[1, i]),
            xytext=(-2, 16 if i else -24),
            textcoords="offset points",
            ha="center",
            color=color,
            weight="bold",
            fontsize=11,
        )
    ax.legend(
        loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0, 1.25), fontsize=12
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Sample number")
    ax.set_ylabel("Difference in expected reading")
    ax.set_xticks(steps)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def render(name: str, root: Path = ROOT) -> Path:
    """Render one plate. Recheck the readings used in its explanatory text."""
    binary = BinaryChannel.read(root / SOURCE)
    model = Oscillator.read(root / OSCILLATOR)
    if (
        binary.prior != (0.5, 0.5)
        or binary.likelihood != ((0.9, 0.2), (0.1, 0.8))
        or not np.array_equal(model.H, [[1, 0, 1], [0, 1, 0.5]])
        or model.steps != 12
        or not np.allclose(model.responses()[1], [-0.1, 0.07], rtol=0, atol=1e-12)
    ):
        raise ValueError("Review the atlas annotations against the new source")
    output = root / "output" / "figures" / f"gnn_atlas_{name}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    draw = {
        "cover": _cover,
        "matrices": _matrices,
        "conditioning": _conditioning,
        "landscape": _landscape,
        "information": _information,
    }[name]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "text.color": INK,
        }
    ):
        fig = plt.figure(figsize=(7, 5.45 if name == "cover" else 4.65), dpi=300)
        try:
            draw(fig, binary, model)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for label in fig.texts:
                extent = label.get_window_extent(renderer)
                if not all(fig.bbox.contains(*point) for point in extent.get_points()):
                    raise ValueError(f"Clipped atlas label {label.get_text()!r}")
            fig.savefig(output, dpi=300, metadata={"Software": "GNN manuscript atlas"})
        finally:
            plt.close(fig)
    return output
