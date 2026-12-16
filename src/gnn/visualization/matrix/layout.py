"""Inspect one discrete model in canonical GNN axes without reducing action slices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from typing import TYPE_CHECKING, Any

import numpy as np

from gnn.extract.pomdp_axes import DEFAULT_ATOL

from ..plotting.utils import contrasting_text_color
from ..theme import (
    ANNOTATION_CELL_LIMIT,
    COLORMAP_PRESETS,
    GENERATIVE_MODEL_COLORS,
    MAX_FIGURE_DIMENSION,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_ROLES = {
    "A": "Observation likelihood",
    "B": "Transition",
    "C": "Preference",
    "D": "Initial state prior",
    "E": "Action prior",
    "F": "Terminal likelihood",
}


def _axis_labels(
    sizes: dict[str, int], labels: Mapping[str, Sequence[str]]
) -> dict[str, list[str]]:
    for axis in labels:
        if axis not in sizes:
            raise ValueError(f"No supplied matrix uses axis {axis!r}")
    result = {}
    for axis, size in sizes.items():
        names = labels.get(axis)
        if axis == "next_state" and names is None and size == sizes.get("state"):
            names = labels.get("state")
        if names is None:
            result[axis] = [str(i) for i in range(size)]
        elif (
            isinstance(names, str)
            or len(names) != size
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != size
        ):
            raise ValueError(f"{axis} requires {size} distinct nonempty labels")
        else:
            result[axis] = list(names)
    return result


def _validate(
    key: str,
    values: np.ndarray,
    axes: list[str],
    sizes: dict[str, int],
    probability: bool,
) -> None:
    if values.ndim != len(axes) or not values.size:
        raise ValueError(f"{key} expects nonempty axes {axes}, got {values.shape}")
    if (
        values.dtype.kind not in "iuf"
        or values.itemsize > 8
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{key} requires finite real numbers up to 64 bits")
    for axis, size in zip(axes, values.shape):
        expected = sizes.setdefault(axis, size)
        if size != expected:
            raise ValueError(f"{key} has {size} entries on {axis}, expected {expected}")
    if probability:
        event = 1 if axes[0] == "action" and key == "A" else 0
        if (
            (values < 0).any()
            or (values > 1).any()
            or not np.allclose(
                values.sum(axis=event, dtype=float), 1, atol=DEFAULT_ATOL, rtol=0
            )
        ):
            raise ValueError(
                f"{key} requires probabilities summing to one over {axes[event]}"
            )


def discrete_matrix_layout(
    matrices: Mapping[str, Any],
    *,
    labels: Mapping[str, Sequence[str]] | None = None,
    preference_space: str = "logits",
    preference_axis: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-ready, ordered panel description for any subset of A through F.

    A[observation, state] can have a leading action axis. B[next_state,
    state] can have a trailing action axis. C defaults to observation logits
    or outcome logits when F[outcome, next_state] is present. Use
    preference_axis="next_state" for direct terminal state preferences.
    D[state] and E[action] are prior probabilities. Only C can contain
    logits. Set preference_space="probabilities" for normalized C.

    Panel axes list rows first, then columns. For a controlled matrix each
    panel carries its zero-based action index. Absent matrices and None are
    recorded in missing. Inputs are never normalized, inferred or averaged.
    """
    for key in matrices:
        if key not in _ROLES:
            raise ValueError(f"Unknown discrete matrix {key!r}")
    if preference_space not in ("logits", "probabilities"):
        raise ValueError("preference_space must be logits or probabilities")
    if preference_axis is None:
        preference_axis = "observation" if matrices.get("F") is None else "outcome"
    if preference_axis not in ("observation", "outcome", "next_state"):
        raise ValueError("preference_axis must be observation, outcome or next_state")

    dimensions = {
        "A": ["observation", "state"],
        "B": ["next_state", "state"],
        "C": [preference_axis],
        "D": ["state"],
        "E": ["action"],
        "F": ["outcome", "next_state"],
    }
    sizes: dict[str, int] = {}
    matrix_axes: dict[str, list[str]] = {}
    panels = []
    for key, role in _ROLES.items():
        if matrices.get(key) is None:
            continue
        if np.ma.is_masked(matrices[key]):
            raise ValueError(f"{key} contains masked values")
        values = np.asarray(matrices[key])
        axes = dimensions[key]
        if values.ndim == 3 and key in ("A", "B"):
            axes = ["action", *axes] if key == "A" else [*axes, "action"]
        _validate(
            key, values, axes, sizes, key != "C" or preference_space == "probabilities"
        )
        matrix_axes[key] = axes
        if key == "C":
            role = f"{role} {preference_space}"
        planes = (
            np.moveaxis(values, axes.index("action"), 0)
            if values.ndim == 3
            else [values]
        )
        for index, plane in enumerate(planes):
            panels.append(
                {
                    "matrix": key,
                    "role": role,
                    "axes": dimensions[key].copy(),
                    "unit": "logit"
                    if key == "C" and preference_space == "logits"
                    else "probability",
                    "action": index if values.ndim == 3 else None,
                    "values": plane.tolist(),
                }
            )
    return {
        "schema": "gnn.discrete_matrix_layout.v1",
        "axes": _axis_labels(sizes, labels or {}),
        "matrix_axes": matrix_axes,
        "missing": [key for key in _ROLES if key not in matrix_axes],
        "preference_space": preference_space,
        "preference_axis": preference_axis,
        "panels": panels,
    }


def _draw_panel(ax: Any, panel: dict[str, Any], labels: dict[str, list[str]]) -> None:
    key, action = panel["matrix"], panel["action"]
    title = f"{key}  ·  {panel['role']}"
    if action is not None:
        title += f"  ·  {labels['action'][action]}"
    ax.set_title(
        title, loc="left", fontsize=11, weight="bold", pad=10, parse_math=False
    )
    values = np.asarray(panel["values"])
    row = panel["axes"][0]
    ax.set_ylabel(row.replace("_", " "))
    ax.set_yticks(range(len(values)), labels[row], parse_math=False)
    ax.tick_params(labelsize=9, length=0)
    if values.ndim == 1:
        bars = ax.barh(
            range(len(values)), values, height=0.55, color=GENERATIVE_MODEL_COLORS[key]
        )
        ax.invert_yaxis()
        ax.axvline(0, color="0.3", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        ax.spines[:].set_visible(False)
        ax.set_xlabel(panel["unit"])
        if panel["unit"] == "logit":
            ax.margins(x=0.24)
        else:
            ax.set_xlim(0, 1.24)
            ax.set_xticks([0, 0.5, 1])
        ax.bar_label(bars, fmt="%.4g", padding=4, fontsize=9)
        return

    column = panel["axes"][1]
    ax.set_xlabel(column.replace("_", " "))
    ax.set_xticks(range(values.shape[1]), labels[column], parse_math=False)
    if sum(map(len, labels[column])) > 26:
        ax.tick_params(axis="x", labelrotation=40)
    image = ax.imshow(
        values,
        cmap=COLORMAP_PRESETS["heatmap"],
        vmin=0,
        vmax=1,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
    )
    if values.size <= ANNOTATION_CELL_LIMIT:
        for (i, j), value in np.ndenumerate(values):
            color = contrasting_text_color(image.cmap(image.norm(value)))
            ax.text(
                j, i, f"{value:.4g}", ha="center", va="center", color=color, fontsize=9
            )
    else:
        ax.figure.colorbar(image, ax=ax, label="probability", shrink=0.8)


def plot_discrete_matrices(
    matrices: Mapping[str, Any],
    *,
    labels: Mapping[str, Sequence[str]] | None = None,
    preference_space: str = "logits",
    preference_axis: str | None = None,
    title: str | None = None,
) -> Figure:
    """Return a caller-owned figure of every supplied matrix, vector and action.

    See discrete_matrix_layout for input conventions. For large models use
    its data directly. This plot requires at least one panel.
    """
    from matplotlib.figure import Figure

    layout = discrete_matrix_layout(
        matrices,
        labels=labels,
        preference_space=preference_space,
        preference_axis=preference_axis,
    )
    count = len(layout["panels"])
    if count == 0:
        raise ValueError("Supply at least one matrix to plot")
    columns = 2 if count == 4 else min(count, 3)
    rows = ceil(count / columns)
    height = 3.3 * rows + 0.8
    if height > MAX_FIGURE_DIMENSION:
        raise ValueError("Too many panels for one figure, use discrete_matrix_layout")
    figure = Figure(figsize=(4.6 * columns, height), layout="constrained")
    heading = title or "Discrete model"
    if layout["missing"]:
        heading += "   ·   Unspecified " + ", ".join(layout["missing"])
    figure.suptitle(heading, fontsize=14, weight="bold", parse_math=False)
    for index, panel in enumerate(layout["panels"], start=1):
        _draw_panel(figure.add_subplot(rows, columns, index), panel, layout["axes"])
    return figure
