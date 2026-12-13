"""Draw the cover and four visual abstracts from the same binary channel.

Coordinates for editorial text are in figure fractions. Every curve, area,
ribbon thickness and numeric annotation is a function of the parsed model.
"""

from __future__ import annotations

from math import log
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from gnn.manuscript.atlas import SOURCE, BinaryChannel, entropy

ROOT = Path(__file__).resolve().parents[2]
NAVY, TEAL, COPPER = "#102841", "#007269", "#BF4625"
PALE, GRAY, GRID = "#DAF1EB", "#485C70", "#CAD7DD"
DARK = "#0C2039"


def _label(
    fig: Figure,
    x: float,
    y: float,
    text: str,
    *,
    color: str = NAVY,
    size: float = 11,
    align: str = "left",
    weight: str = "normal",
) -> None:
    fig.text(
        x, y, text, va="center", ha=align, color=color, fontsize=size, fontweight=weight
    )


def _panel(fig: Figure) -> Axes:
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return ax


def _cover(fig: Figure, m: BinaryChannel) -> None:
    """Alluvial chart with joint mass encoded by cross-section, in vertical units."""
    fig.set_facecolor(DARK)
    ax = _panel(fig)
    colors = ["#5DEAEB", "#FFC586"]
    for x, title in ((0.05, "HIDDEN STATE"), (0.95, "OBSERVATION")):
        _label(
            fig,
            x,
            0.95,
            title,
            color="#AFCDDB",
            weight="bold",
            size=10,
            align="left" if x < 0.5 else "right",
        )
    start, end = 0.156, 0.844
    # A separate chart lane for each endpoint with a fixed gap between lanes.
    height = 0.645
    left = [0.866, 0.866 - height * m.prior[0] - 0.115]
    right = [0.866 - height * m.evidence(1) - 0.115, 0.866]
    t = np.linspace(0, 1, 360)
    u = t * t * (3 - 2 * t)
    x = start + (end - start) * t
    for s in (0, 1):
        for o in (0, 1):
            width = height * m.joint(o)[s]
            top = (1 - u) * left[s] + u * right[o]
            ax.fill_between(x, top - width, top, color=DARK)
            ax.fill_between(x, top - width, top, color=colors[s], alpha=0.12)
            for fraction in np.linspace(0.007, 0.993, max(5, round(215 * width))):
                ax.plot(
                    x,
                    top - width * fraction,
                    lw=0.58,
                    color=colors[s],
                    alpha=0.88 - 0.45 * fraction,
                )
            for xx, yy in ((start, left[s]), (end, right[o])):
                ax.plot(
                    [xx, xx],
                    [yy - width, yy],
                    color=colors[s],
                    lw=3.4,
                    solid_capstyle="butt",
                )
            left[s] -= width
            right[o] -= width
    for i in (0, 1):
        for label, x0, y0, mass in (
            ("s", 0.077, left[i], m.prior[i]),
            ("o", 0.923, right[i], m.evidence(i)),
        ):
            mid = y0 + height * mass / 2
            _label(
                fig,
                x0,
                mid + 0.033,
                rf"$ {label}={i} $",
                color="white",
                size=13,
                align="center",
            )
            _label(
                fig,
                x0,
                mid - 0.032,
                f"{mass:.0%}",
                color=colors[i] if label == "s" else "#C1D9E2",
                size=13,
                weight="bold",
                align="center",
            )
    _label(
        fig,
        0.5,
        0.020,
        "Ribbon width gives the joint probability of a state and an observation.",
        color="#D8E9F2",
        size=10.7,
        align="center",
    )


def _matrices(fig: Figure, m: BinaryChannel) -> None:
    ax = _panel(fig)
    for k, (heading, sub) in enumerate(
        (
            ("Likelihood  A", "observed outcome"),
            ("Action  0", "next state"),
            ("Action  1", "next state"),
        )
    ):
        center = 0.162 + k * 0.338
        _label(fig, center, 0.94, heading, size=14, weight="bold", align="center")
        _label(fig, center, 0.865, sub + "  ↓", size=10, color=GRAY, align="center")
        for s in (0, 1):
            for row in (0, 1):
                p = m.likelihood[row][s] if k == 0 else m.transitions[row][s][k - 1]
                x = center + (s - 0.5) * 0.137
                y = 0.685 - row * 0.193
                color = TEAL if p >= 0.5 else PALE
                ax.add_patch(
                    Rectangle((x - 0.066, y - 0.093), 0.132, 0.186, fc=color, ec="none")
                )
                _label(
                    fig,
                    x,
                    y,
                    f"{p:.2f}",
                    size=15,
                    weight="bold",
                    color="white" if p >= 0.5 else NAVY,
                    align="center",
                )
            _label(fig, x, 0.345, f"s = {s}", size=10.6, color=GRAY, align="center")
        _label(
            fig,
            center,
            0.241,
            "state  →" if k == 0 else "previous state  →",
            size=10.5,
            align="center",
        )
    ax.axhline(0.164, xmin=0.02, xmax=0.98, color=GRID, lw=1)
    _label(
        fig,
        0.5,
        0.073,
        "Read each column from row 0 to row 1. Dark cells carry at least half of the mass.",
        size=11,
        align="center",
    )


def _conditioning(fig: Figure, m: BinaryChannel) -> None:
    ax = _panel(fig)
    for o in (0, 1):
        y = 0.89 - o * 0.424
        z = m.evidence(o)
        _label(fig, 0.018, y, f"Observation {o}", weight="bold", size=14)
        _label(fig, 0.978, y, rf"$p(o={o})={z:.2f}$", size=13, align="right")
        for i, (lab, parts) in enumerate(
            (("Joint mass", m.joint(o)), ("Posterior", m.posterior(o)))
        ):
            yp = y - 0.144 - i * 0.143
            _label(fig, 0.018, yp, lab, size=11, color=GRAY)
            ax.add_patch(
                Rectangle(
                    (0.219, yp - 0.056),
                    0.759,
                    0.112,
                    ec="none",
                    fc="#EDFFF9" if i else "#EFF3F6",
                )
            )
            start = 0.219
            for j, p in enumerate(parts):
                width = 0.759 * p
                ax.add_patch(
                    Rectangle(
                        (start, yp - 0.056),
                        width,
                        0.112,
                        ec="none",
                        fc=(TEAL, COPPER)[j],
                    )
                )
                inside = i == 1 or width > 0.086
                if inside:
                    _label(
                        fig,
                        start + width / 2,
                        yp,
                        f"{p:.3f}" if i else f"{p:.2f}",
                        color="white",
                        size=9.5 if width < 0.11 else 11,
                        weight="bold",
                        align="center",
                    )
                else:
                    # Narrow joint cells are labelled above the bar at their midpoint.
                    _label(
                        fig,
                        start + width / 2,
                        yp + 0.100,
                        f"{p:.2f}",
                        size=10.5,
                        color=(TEAL, COPPER)[j],
                        weight="bold",
                        align="center",
                    )
                    ax.vlines(
                        start + width / 2,
                        yp + 0.056,
                        yp + 0.076,
                        color=(TEAL, COPPER)[j],
                    )
                start += width
        ax.axhline(y - 0.365, xmin=0.018, xmax=0.978, color=GRID, lw=1)
    _label(fig, 0.219, 0.042, "State 0", size=11, color=TEAL, weight="bold")
    _label(fig, 0.415, 0.042, "State 1", size=11, color=COPPER, weight="bold")
    _label(
        fig, 0.978, 0.042, "Full bar = unit mass", color=GRAY, align="right", size=11
    )


def _axes(fig: Figure, xlabel: str) -> Axes:
    ax = fig.add_axes((0.097, 0.168, 0.863, 0.70))
    ax.set_xlim(0, 1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=GRAY, labelsize=10, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=11, color=NAVY, labelpad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    return ax


def _landscape(fig: Figure, m: BinaryChannel) -> None:
    ax = _axes(fig, "Trial probability of state 0")
    grid = np.linspace(0, 1, 801)
    mode = m.posterior(0)[0]
    bound = -log(m.evidence(0))
    values = np.array([m.free_energy(x, 0) for x in grid])
    ax.set_ylim(0, max(values) * 1.07)
    _label(fig, 0.03, 0.956, "Free energy in nats", weight="bold", size=12)
    _label(fig, 0.97, 0.956, "Observation 0", color=GRAY, align="right")
    ax.fill_between(grid, bound, values, color=PALE)
    ax.plot(grid, values, color=TEAL, lw=2.7)
    ax.axhline(bound, color=COPPER, ls=(0, (4, 3)), lw=1.25)
    ax.text(0.025, bound - 0.19, f"Surprise  {bound:.3f}", color=COPPER, fontsize=11)
    for x, name, xy in (
        (m.prior[0], "Prior", (0.35, 0.82)),
        (mode, "Posterior", (0.68, 0.605)),
    ):
        y = m.free_energy(x, 0)
        ax.scatter(x, y, s=100, color=NAVY, edgecolors="white", lw=1.5, zorder=5)
        ax.annotate(
            f"{name}   x = {x:.3f}\nF = {y:.3f}",
            xy=(x, y),
            xytext=xy,
            textcoords="axes fraction",
            va="center",
            ha="left",
            fontsize=11,
            color=NAVY,
            arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.9, "shrinkB": 6},
        )
    ax.text(
        0.038,
        0.48,
        "KL gap",
        transform=ax.transAxes,
        fontsize=11,
        color=TEAL,
        fontweight="bold",
    )


def _information(fig: Figure, m: BinaryChannel) -> None:
    ax = _axes(fig, "Prior probability of state 0")
    grid = np.linspace(0, 1, 801)
    upper = [entropy(x) for x in grid]
    info = [m.information(x) for x in grid]
    ax.set_ylim(0, 0.76)
    _label(fig, 0.03, 0.954, "Information in nats", weight="bold", size=12)
    _label(fig, 0.97, 0.954, "Fixed sensor, varying prior", color=GRAY, align="right")
    ax.fill_between(grid, info, upper, color="#EAF0F5")
    ax.plot(grid, upper, lw=1.6, color=NAVY)
    ax.fill_between(grid, 0, info, color=PALE)
    ax.plot(grid, info, color=TEAL, lw=2.7)
    x = m.prior[0]
    value = m.information(x)
    ax.text(0.5, 0.53, "Residual uncertainty", color=GRAY, fontsize=11, ha="center")
    ax.text(
        0.5,
        0.45,
        rf"$H(S\mid O)={entropy(x) - value:.3f}$",
        color=NAVY,
        fontsize=13,
        ha="center",
    )
    ax.scatter(x, value, s=88, color=COPPER, edgecolors="white", lw=1.5, zorder=5)
    ax.text(
        0.5, 0.149, "Expected gain", color=TEAL, fontsize=11, ha="center", weight="bold"
    )
    ax.text(0.5, 0.068, rf"$I(S;O)={value:.3f}$", color=TEAL, fontsize=13, ha="center")
    ax.text(
        0.5, 0.708, rf"$H(S)={entropy(x):.3f}$", color=NAVY, fontsize=11, ha="center"
    )


def render(name: str, root: Path = ROOT) -> Path:
    """Render one registered plate without mutating other outputs."""
    m = BinaryChannel.read(root / SOURCE)
    # Authored prose and annotation placement describe this particular witness.
    # A different model requires an editorial review as well as fresh numbers.
    if (
        m.prior != (0.5, 0.5)
        or m.likelihood != ((0.9, 0.2), (0.1, 0.8))
        or any(m.transitions[s][s] != (0.95, 0.05) for s in (0, 1))
    ):
        raise ValueError(
            "Review the atlas narrative and layout for the new sensor or transitions"
        )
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
        {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
    ):
        fig = plt.figure(figsize=(7, 5.45 if name == "cover" else 4.65), dpi=300)
        try:
            draw(fig, m)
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
