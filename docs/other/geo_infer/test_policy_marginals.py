"""Reproduce the GEO factored trace and test a change of decision rule."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest


def test_factored_example_separates_a_plan_from_its_first_action() -> None:
    script = Path(__file__).with_name("policy_marginals.py")
    data = json.loads(subprocess.check_output([sys.executable, "-I", str(script)]))
    # Compare against the independent GEO consumer at observation [0, 2].
    assert data["vfe"] == pytest.approx(1.705582, abs=5e-7, rel=0)
    assert data["costs"] == pytest.approx(
        [
            -0.7998899522775873,
            -0.7442510926875743,
            -0.6924448362662394,
            -0.7478012478408915,
        ],
        abs=2e-14,
        rel=0,
    )
    # Entropy of the first and second reports minus their joint entropy,
    # evaluated independently with rational mixing weights.
    assert data["report_mutual_information"] == pytest.approx(
        [0.032406413474, 0.030959277279, 0.029204896996, 0.030934481207],
        abs=5e-13,
        rel=0,
    )
    assert data["unit"]["probabilities"] == pytest.approx(
        [0.106574, 0.201613, 0.287152, 0.404661], abs=5e-7, rel=0
    )
    assert data["unit"]["most_likely_plan"] == 3
    assert data["unit"]["stay"] < 0.5
    assert data["scaled"]["most_likely_plan"] == 3
    assert data["scaled"]["stay"] > 0.5
    action, plan = data["action_tie"], data["plan_tie"]
    assert 0 < action < 24 < plan
    weights = [
        p * math.exp(-action * g)
        for p, g in zip([0.1, 0.2, 0.3, 0.4], data["costs"], strict=True)
    ]
    assert sum(weights[:2]) == pytest.approx(sum(weights[2:]), rel=2e-14)
    g0, g1, g2, g3 = data["costs"]
    assert plan == pytest.approx(math.log(4) / (g3 - g0), abs=1e-12)
    assert g0 < g3 < g1 < g2
    assert g3 - g0 > 2 * (g1 - g3)
