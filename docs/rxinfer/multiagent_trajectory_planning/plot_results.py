"""Draw the figures for a finished trajectory-planning run.

The Julia scripts in this folder only compute and save data. This script reads
those CSV files and draws the figures with Matplotlib, so the Julia project
needs no plotting package.

Usage, from the repository root:

    uv run python docs/rxinfer/multiagent_trajectory_planning/plot_results.py RESULTS_DIR

RESULTS_DIR is a folder written by ``run_experiment.jl`` or
``MultiAgentTrajectoryPlanning.jl``. Every folder below it that holds a
``paths.csv`` is drawn. Figures go to a ``figures`` folder beside the data.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Rectangle

LIMIT = 20.0  # half-width of the square scene
ARROW_SCALE = 25  # controls are small compared with the scene
COLORS = plt.get_cmap("tab10").colors  # type: ignore[attr-defined]


def _rows(path: Path) -> list[list[float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [[float(cell) for cell in row] for row in csv.reader(handle) if row]


def load_series(path: Path) -> np.ndarray:
    """Read ``agent,step,x,y`` rows into an array of shape (agents, steps, 2)."""
    rows = _rows(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    agents = int(max(row[0] for row in rows))
    steps = int(max(row[1] for row in rows))
    series = np.full((agents, steps, 2), np.nan)
    for agent, step, x, y in rows:
        series[int(agent) - 1, int(step) - 1] = (x, y)
    if not np.isfinite(series).all():
        raise ValueError(f"{path} has missing or non-finite values")
    return series


def obstacle_distance(obstacles: list[list[float]], points: np.ndarray) -> np.ndarray:
    """Signed distance used by the model: soft minimum over the rectangles."""
    distances = []
    for x, y, width, height in obstacles:
        dx = np.abs(points[..., 0] - x) - width / 2
        dy = np.abs(points[..., 1] - y) - height / 2
        outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        distances.append(np.where((dx > 0) | (dy > 0), outside, np.maximum(dx, dy)))
    scaled = -10.0 * np.stack(distances)
    peak = scaled.max(axis=0)
    return -(peak + np.log(np.exp(scaled - peak).sum(axis=0))) / 10.0


def _scene(ax: Axes, obstacles: list[list[float]], title: str) -> None:
    ax.set(xlim=(-LIMIT, LIMIT), ylim=(-LIMIT, LIMIT), aspect="equal", title=title)
    ax.set(xlabel="x", ylabel="y")
    for x, y, width, height in obstacles:
        corner = (x - width / 2, y - height / 2)
        ax.add_patch(Rectangle(corner, width, height, color="black", alpha=0.35))


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _animate(fig: plt.Figure, draw: object, steps: int, path: Path, fps: int) -> Path:
    animation = FuncAnimation(fig, draw, frames=steps)  # type: ignore[arg-type]
    animation.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return path


def draw_run(data_dir: Path) -> list[Path]:
    """Draw every figure for one run and return the files written."""
    paths = load_series(data_dir / "paths.csv")
    controls = load_series(data_dir / "controls.csv")
    variances = load_series(data_dir / "uncertainties.csv")
    if not paths.shape == controls.shape == variances.shape:
        raise ValueError(f"{data_dir}: the three CSV files describe different runs")
    n_agents, n_steps, _ = paths.shape

    # Runs saved before December 2026 have no scene files.
    scene, team = data_dir / "obstacles.csv", data_dir / "agents.csv"
    obstacles = _rows(scene) if scene.is_file() else []
    # radius, start x, start y, target x, target y
    agents = _rows(team) if team.is_file() else []

    output = data_dir / "figures"
    output.mkdir(exist_ok=True)
    written: list[Path] = []
    time = np.arange(1, n_steps + 1)

    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    _scene(ax, obstacles, "Planned paths, with two standard deviations")
    spread = 2 * np.sqrt(variances.max(axis=2))
    for k in range(n_agents):
        ax.plot(*paths[k].T, color=COLORS[k % 10], label=f"Agent {k + 1}")
        for center, radius in zip(paths[k][::5], spread[k][::5], strict=True):
            ax.add_patch(Circle(center, radius, color=COLORS[k % 10], alpha=0.15))
        ax.plot(*paths[k, 0], "o", color=COLORS[k % 10])
        ax.plot(*paths[k, -1], "s", color=COLORS[k % 10])
    ax.legend(title="Circle: start, square: end", fontsize=8)
    written.append(_save(fig, output / "paths.png"))

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for k in range(n_agents):
        magnitude = np.linalg.norm(controls[k], axis=1)
        ax.plot(time, magnitude, color=COLORS[k % 10], label=f"Agent {k + 1}")
    ax.set(xlabel="Step", ylabel="Control magnitude", title="Control magnitudes")
    ax.legend()
    ax.grid(alpha=0.3)
    written.append(_save(fig, output / "control_magnitudes.png"))

    if obstacles:
        axis = np.linspace(-LIMIT, LIMIT, 200)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1)
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        mesh = ax.pcolormesh(
            axis, axis, obstacle_distance(obstacles, grid), cmap="viridis"
        )
        _scene(ax, obstacles, "Distance to the nearest obstacle")
        fig.colorbar(mesh, ax=ax, label="Distance (negative inside)")
        written.append(_save(fig, output / "obstacle_distance.png"))

    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")

    def draw_paths(step: int) -> None:
        ax.clear()
        _scene(ax, obstacles, f"Step {step + 1} of {n_steps}")
        for k in range(n_agents):
            color = COLORS[k % 10]
            radius = agents[k][0] if agents else 0.8
            ax.plot(*paths[k, : step + 1].T, "--", color=color)
            ax.add_patch(Circle(paths[k, step], radius, color=color))
            target = agents[k][3:5] if agents else paths[k, -1]
            ax.add_patch(Circle(target, radius, color=color, alpha=0.2))

    written.append(_animate(fig, draw_paths, n_steps, output / "paths.gif", 15))

    fig, axes = plt.subplots(figsize=(6, 6), layout="constrained")

    def draw_controls(step: int) -> None:
        axes.clear()
        _scene(axes, obstacles, f"Control at step {step + 1} (arrows x{ARROW_SCALE})")
        for k in range(n_agents):
            color = COLORS[k % 10]
            axes.plot(*paths[k, step], "o", color=color, label=f"Agent {k + 1}")
            axes.annotate(
                "",
                xy=paths[k, step] + ARROW_SCALE * controls[k, step],
                xytext=paths[k, step],
                arrowprops={"arrowstyle": "->", "color": color, "linewidth": 2},
            )
        axes.legend(loc="upper right", fontsize=8)

    written.append(_animate(fig, draw_controls, n_steps, output / "controls.gif", 10))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw trajectory-planning figures.")
    parser.add_argument("results", type=Path, help="folder with saved results")
    results = parser.parse_args(argv).results
    runs = sorted(path.parent for path in results.rglob("paths.csv"))
    if not runs:
        parser.error(f"no paths.csv found under {results}")
    for run in runs:
        for path in draw_run(run):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
