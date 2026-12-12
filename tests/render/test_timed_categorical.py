"""Small exact witnesses for slice order, joint symbols and feedback timing."""

from copy import deepcopy
from typing import Any

import pytest

from gnn.render.timed_categorical import TimedModelError, lower_timed_model


def _model() -> dict[str, Any]:
    # Drive sets the new bit. The new flag is old bit XOR report XOR pick.
    def axis(name: str, role: str = "observed", offset: int = 0) -> dict[str, Any]:
        return {"name": name, "offset": offset, "role": role, "size": 2}

    return {
        "storage": "first-axis-fastest",
        "profile": "two switches",
        "state_order": ["bit", "flag"],
        "action": "drive",
        "choice": "pick",
        "outcome": "report",
        "domains": dict(bit=2, flag=2, drive=2, pick=2, report=2),
        "prior": {"bit": ["1/3", "2/3"], "flag": ["0.25", "0.75"]},
        "trace": {"drive": [1, 0], "pick": [0, 0, 1], "report": [1, 0, 0]},
        "utility": [-2, 0.5],
        "tables": {
            "move": {
                "axes": [axis("bit", "latent", 1), axis("drive", "action")],
                "cells": [1, 0, 0, 1],
            },
            "memory": {
                "axes": [
                    axis("flag", "latent", 1),
                    axis("bit", "latent"),
                    axis("report"),
                    axis("pick"),
                ],
                "cells": [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1],
            },
            "read": {
                "axes": [axis("report"), axis("pick"), axis("flag", "latent")],
                "cells": ["1/10", "9/10", "1/5", "4/5", "3/10", "7/10", "2/5", "3/5"],
            },
            "select": {
                "axes": [axis("pick"), axis("bit", "latent")],
                "cells": ["3/4", "1/4", "1/4", "3/4"],
            },
        },
    }


def test_joint_state_feedback_and_forecast() -> None:
    model = _model()
    original = deepcopy(model)
    data = lower_timed_model(model)
    assert original == model
    assert data["prior"] == [1 / 12, 1 / 4, 1 / 6, 1 / 2]
    zero, first, last = [0] * 4, [1, 1, 0, 0], [0, 0, 1, 1]
    assert data["steps"] == [[zero, zero, last, first], [first, last, zero, zero]]
    # The last pick is 1. Reusing the preceding one would reverse the two rows.
    assert data["future"] == [[last, first, zero, zero], [zero, zero, last, first]]
    assert data["observed"] == [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]]
    assert data["choice"][0] == [0.75, 0.75, 0.25, 0.25]
    assert data["laws"][1][0] == [0.2, 0.4, 0.2, 0.4]
    assert data["sensors"][0][2] == [0.05, 0.10, 0.15, 0.30]
    assert data["utility"] == [-2.0, 0.5]
    assert data["sensors"][0] is not data["sensors"][1]


def test_equal_width_parent_reindexing() -> None:
    model = _model()
    baseline = lower_timed_model(model)
    read = model["tables"]["read"]
    read["axes"][1:] = reversed(read["axes"][1:])
    assert lower_timed_model(model)["sensors"] != baseline["sensors"]
    # Moving the corresponding middle columns restores the original law.
    values = read["cells"]
    values[2:6] = values[4:6] + values[2:4]
    assert lower_timed_model(model) == baseline


def test_single_state_factor_without_choice() -> None:
    data = _model()
    data["choice"] = None
    data["state_order"] = ["bit"]
    del data["prior"]["flag"], data["domains"]["flag"], data["domains"]["pick"]
    del data["trace"]["pick"], data["tables"]["read"], data["tables"]["memory"]
    sensor = data["tables"].pop("select")
    sensor["axes"][0]["name"] = "report"
    data["tables"]["sensor"] = sensor
    result = lower_timed_model(data)
    assert result["choice"] == [[1.0, 1.0]]
    assert result["laws"] == [[[0.75, 0.25], [0.25, 0.75]]]
    assert result["sensors"] == result["laws"] * 3


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        (("state_order",), ["flag", "flag"], "distinct"),
        (("state_order",), [], "state_order"),
        (("storage",), "row-major", "first-axis-fastest"),
        (("domains", "flag"), True, "domain"),
        (("domains", "pick"), 1, "choice"),
        (("domains", "bit"), 257, "domain"),
        (("domains", "bit"), 256, "expansion"),
        (("trace", "report"), [0] * 65, "64"),
        (("trace", "drive"), [0, 1, 0], "length"),
        (("trace", "report", 1), True, "domain"),
        (("trace", "pick", 2), 2, "domain"),
        (("utility", 1), float("nan"), "finite"),
        (("prior", "bit", 1), "1/2", "sum to one"),
        (("tables", "read", "cells", 1), 0.9, "exact probabilities"),
        (("tables", "read", "cells", 1), "-1/2", "exact probabilities"),
        (("tables", "read", "cells", 1), "1/0", "zero denominator"),
        (("tables", "read", "cells", 1), "1e999999", "exact probabilities"),
        (("tables", "read", "cells", 7), "0.600000000000001", "column 3"),
        (("tables", "read", "cells"), [[1, 0]], "cells"),
        (("tables", "read", "axes", 1, "offset"), -1, "offset"),
        (("tables", "memory", "axes", 2, "offset"), 1, "offset"),
        (("tables", "memory", "axes", 0, "offset"), True, "offset"),
        (("tables", "memory", "axes", 2, "role"), "action", "role"),
        (("tables", "read", "axes", 2, "size"), 3, "size"),
        (("tables", "read", "axes", 0, "name"), "pick", "same-slice"),
        (("tables", "memory", "axes", 2, "name"), "pick", "duplicate parent"),
        (("tables", "memory", "axes", 0, "name"), "bit", "duplicate child"),
        (("tables", "read", "axes", 1), {}, "axis"),
    ],
)
def test_invalid_declaration(
    path: tuple[str | int, ...], value: object, reason: str
) -> None:
    model = _model()
    node: Any = model
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    with pytest.raises(TimedModelError, match=reason):
        lower_timed_model(model)


def test_same_slice_cycle_refused() -> None:
    model = _model()
    tables = model["tables"]
    tables["select"]["axes"][1] = tables["read"]["axes"][0]
    with pytest.raises(TimedModelError, match="same-slice"):
        lower_timed_model(model)


def test_support_is_checked_before_conditioning() -> None:
    model = _model()
    model["tables"]["select"]["cells"] = ["3/4", "1/4", 1, 0]
    with pytest.raises(TimedModelError, match="choice 1 under action 1"):
        lower_timed_model(model)
    model["trace"]["pick"][1] = 1
    with pytest.raises(TimedModelError, match="zero evidence probability at slice 1"):
        lower_timed_model(model)
