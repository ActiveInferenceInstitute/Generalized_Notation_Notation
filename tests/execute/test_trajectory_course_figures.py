"""The trajectory course's figures come from saved CSV data alone."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

COURSE = (
    Path(__file__).resolve().parents[2] / "docs/rxinfer/multiagent_trajectory_planning"
)


@pytest.fixture(scope="module")
def plots() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "trajectory_plot_results", COURSE / "plot_results.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_distance_matches_the_rectangle_geometry(plots: ModuleType) -> None:
    points = np.array([[0.0, 0.0], [6.0, 0.0], [8.0, 6.5], [0.0, 2.0]])
    distance = plots.obstacle_distance([[0.0, 0.0, 10.0, 5.0]], points)
    np.testing.assert_allclose(distance, [-2.5, 1.0, 5.0, -0.5])


def test_saved_results_are_drawn_with_and_without_a_scene(
    plots: ModuleType, tmp_path: Path
) -> None:
    saved = COURSE / "results/2025-06-07_12-36-09/data"
    for name in ("paths.csv", "controls.csv", "uncertainties.csv"):
        # Four steps per agent keep the animations short.
        rows = (saved / name).read_text(encoding="utf-8").splitlines()
        kept = [row for row in rows if int(row.split(",")[1]) <= 4]
        for run in ("old", "new"):
            (tmp_path / run).mkdir(exist_ok=True)
            (tmp_path / run / name).write_text("\n".join(kept), encoding="utf-8")
    (tmp_path / "new/obstacles.csv").write_text("5.0,-1.0,3.0,10.0\n")
    (tmp_path / "new/agents.csv").write_text("1.0,0.0,0.0,1.0,1.0\n" * 4)

    assert plots.main([str(tmp_path)]) == 0

    figures = {"paths.png", "control_magnitudes.png", "paths.gif", "controls.gif"}
    old = {path.name for path in (tmp_path / "old/figures").iterdir()}
    new = {path.name for path in (tmp_path / "new/figures").iterdir()}
    assert old == figures
    assert new == figures | {"obstacle_distance.png"}


def test_incomplete_data_is_refused(plots: ModuleType, tmp_path: Path) -> None:
    shutil.copy(COURSE / "results/2025-06-07_12-36-09/data/paths.csv", tmp_path)
    path = tmp_path / "paths.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        plots.load_series(path)
