"""Inspect stored values, axis names and rendered artists independently."""

from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import pytest

from gnn.visualization import (
    collect_visualization_matrices,
    discrete_matrix_layout,
    plot_discrete_matrices,
)
from gnn.visualization import matrix as matrix_api


def test_all_slices_and_vectors_survive_json_round_trip() -> None:
    rng = np.random.default_rng(49)
    # All axis lengths differ so even a single swapped axis is observable.
    source = {
        "A": rng.dirichlet(np.ones(3), size=(5, 2)).transpose(0, 2, 1),
        "B": rng.dirichlet(np.ones(4), size=(2, 5)).transpose(2, 0, 1),
        "C": np.arange(-3, 3),
        "D": [0.25, 0.75],
        "E": rng.dirichlet(np.ones(5)),
        "F": rng.dirichlet(np.ones(6), size=4).T,
    }
    labels = {"state": ["s0", "s1"], "action": list("abcde")}
    layout = json.loads(
        json.dumps(discrete_matrix_layout(source, labels=labels), allow_nan=False)
    )
    assert layout["schema"] == "gnn.discrete_matrix_layout.v1"
    assert layout["missing"] == []
    assert layout["matrix_axes"] == {
        "A": ["action", "observation", "state"],
        "B": ["next_state", "state", "action"],
        "C": ["outcome"],
        "D": ["state"],
        "E": ["action"],
        "F": ["outcome", "next_state"],
    }
    assert layout["axes"]["next_state"] == list("0123")
    assert layout["axes"]["action"] == labels["action"]
    assert layout["preference_axis"] == "outcome"
    assert layout["preference_space"] == "logits"
    panels = layout["panels"]
    assert "".join(p["matrix"] for p in panels) == "AAAAABBBBBCDEF"
    for index in range(5):
        likelihood, transition = panels[index], panels[5 + index]
        assert likelihood["action"] == transition["action"] == index
        assert likelihood["axes"] == ["observation", "state"]
        assert transition["axes"] == ["next_state", "state"]
        np.testing.assert_array_equal(likelihood["values"], source["A"][index])
        np.testing.assert_array_equal(transition["values"], source["B"][:, :, index])
    for panel in panels[10:]:
        assert panel["action"] is None
        np.testing.assert_array_equal(panel["values"], source[panel["matrix"]])


def test_parsed_action_first_transitions_are_oriented_exactly_once() -> None:
    parsed = {
        "parameters": {
            "b_tensor_order": "action_previous_state_next_state",
            "B": [[[0.7, 0.3], [0.2, 0.8]], [[0, 1], [0.4, 0.6]]],
        }
    }
    layout = matrix_api.discrete_matrix_layout(collect_visualization_matrices(parsed))
    assert [p["values"] for p in layout["panels"]] == [
        [[0.7, 0.2], [0.3, 0.8]],
        [[0, 0.4], [1, 0.6]],
    ]


def test_partial_passive_model_keeps_singletons_without_synthesizing_defaults() -> None:
    layout = discrete_matrix_layout(
        {"B": [[1.0]], "C": [1.0], "F": None},
        labels={"state": ["rest"]},
        preference_space="probabilities",
        preference_axis="next_state",
    )
    assert layout["missing"] == ["A", "D", "E", "F"]
    assert layout["axes"] == {"state": ["rest"], "next_state": ["rest"]}
    assert layout["panels"][0]["action"] is None
    assert layout["panels"][1]["axes"] == ["next_state"]
    assert layout["panels"][1]["role"] == "Preference probabilities"
    assert layout["panels"][1]["unit"] == "probability"
    assert discrete_matrix_layout({"B": [[[1]]]})["panels"][0]["action"] == 0
    assert discrete_matrix_layout({})["missing"] == list("ABCDEF")
    with pytest.raises(ValueError, match="at least one"):
        plot_discrete_matrices({})


def test_signed_logits_and_probability_colours_match_the_figure() -> None:
    source = {
        "A": [[0.9, 0.2], [0.1, 0.8]],
        "B": np.stack([np.eye(2), np.fliplr(np.eye(2))], axis=2),
        "C": [-3, 0.5],
        "D": [0, 1],
        "E": [0.8, 0.2],
    }
    labels = {
        "state": ["off", "on"],
        "next_state": ["cold", "hot"],
        "action": ["hold", "switch"],
        "observation": ["dim", "bright"],
    }
    figure = matrix_api.plot_discrete_matrices(source, labels=labels, title="Switch")
    output = BytesIO()
    figure.savefig(output, format="png", dpi=60)
    assert output.getvalue().startswith(b"\x89PNG")
    assert "Unspecified F" in figure.get_suptitle()
    likelihood, first, second, preference, prior, habit = figure.axes
    assert first.get_title(loc="left").endswith("hold")
    assert second.get_title(loc="left").endswith("switch")
    assert [tick.get_text() for tick in first.get_xticklabels()] == ["off", "on"]
    assert [tick.get_text() for tick in first.get_yticklabels()] == ["cold", "hot"]
    for ax, values in zip(
        [likelihood, first, second], [source["A"], np.eye(2), np.fliplr(np.eye(2))]
    ):
        np.testing.assert_array_equal(ax.images[0].get_array(), values)
        assert ax.images[0].get_clim() == (0, 1)
        assert ax.images[0].origin == "upper"
        assert len(ax.texts) == 4
    for ax, key in zip([preference, prior, habit], "CDE"):
        assert [bar.get_width() for bar in ax.patches] == source[key]
    assert preference.get_xlabel() == "logit"
    assert preference.get_ylabel() == "observation"
    assert prior.get_xlabel() == habit.get_xlabel() == "probability"


def test_large_panel_uses_colour_scale_and_preserves_values() -> None:
    matrix = np.eye(6)
    figure = plot_discrete_matrices({"A": matrix})
    panel, scale = figure.axes
    assert not panel.texts
    assert scale.get_ylabel() == "probability"
    np.testing.assert_array_equal(panel.images[0].get_array(), matrix)
    with pytest.raises(ValueError, match="discrete_matrix_layout"):
        plot_discrete_matrices({"B": np.ones((1, 1, 200))})


@pytest.mark.parametrize(
    ("source", "kwargs", "message"),
    [
        ({"P": [1]}, {}, "Unknown"),
        ({"D": []}, {}, "nonempty"),
        ({"D": [[0, 1]]}, {}, "nonempty"),
        ({"D": [np.inf]}, {}, "finite"),
        ({"C": [np.nan]}, {}, "finite"),
        ({"C": [1j]}, {}, "finite"),
        ({"C": ["1"]}, {}, "finite"),
        ({"C": np.ma.array([0, 1], mask=[0, 1])}, {}, "masked"),
        ({"B": [[1.1], [-0.1]]}, {}, "next_state"),
        ({"A": [[[0.9]], [[0.1]]]}, {}, "observation"),
        ({"C": [2, -1]}, {"preference_space": "probabilities"}, "observation"),
        ({"C": [1]}, {"preference_axis": "reward"}, "preference_axis"),
        ({"C": [1]}, {"preference_space": "auto"}, "preference_space"),
        ({"A": [[1, 1]], "D": [1]}, {}, "state"),
        ({"B": [[[1, 1]]], "E": [1]}, {}, "action"),
        ({"B": [[1]], "F": [[1, 1]]}, {}, "next_state"),
        ({"C": [-1, 2], "F": [[1]]}, {}, "outcome"),
        ({"D": [1]}, {"labels": {"observation": ["a"]}}, "observation"),
        ({"D": [1]}, {"labels": {"state": "a"}}, "distinct"),
        ({"D": [1]}, {"labels": {"state": [""]}}, "distinct"),
        ({"D": [0, 1]}, {"labels": {"state": ["a", "a"]}}, "distinct"),
    ],
)
def test_ambiguous_or_invalid_inputs_are_rejected(source, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        discrete_matrix_layout(source, **kwargs)
