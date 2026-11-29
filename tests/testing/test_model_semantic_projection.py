"""Independent model mutations and round-trip verdict regressions."""

import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gnn.parsers import GNNFormat, GNNParsingSystem
from gnn.parsers.common import (
    Connection,
    Equation,
    GNNInternalRepresentation,
    Parameter,
    TimeSpecification,
    Variable,
)
from gnn.parsers.model_semantics import semantic_digest, semantic_projection
from gnn.testing.round_trip_report import RoundTripReportMixin
from gnn.testing.round_trip_results import ComprehensiveTestReport, RoundTripResult
from gnn.testing.round_trip_tester import GNNRoundTripTester


def model() -> GNNInternalRepresentation:
    return GNNInternalRepresentation(
        model_name="two-declarations",
        variables=[Variable(name="a", dimensions=[2, 3]), Variable(name="b")],
        connections=[Connection(source_variables=["a", "b"], target_variables=["a"])],
        parameters=[Parameter(name="a", value=[[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])],
        equations=[Equation(content="a=b")],
        time_specification=TimeSpecification(time_type="Discrete", step_size=1.0),
        extensions={"model_options": {"approved": False, "limit": 0}},
    )


def test_projection_stable_for_checkout_source_reparsed_twice() -> None:
    fixture = (
        Path(__file__).resolve().parents[2] / "input/gnn_files/discrete/simple_mdp.md"
    )
    system = GNNParsingSystem()
    one, two = system.parse_file(fixture), system.parse_file(fixture)
    assert one.success and two.success
    assert one.model.variables[0].id != two.model.variables[0].id
    assert semantic_digest(one.model) == semantic_digest(two.model)
    assert semantic_projection(one.model)["schema"] == "gnn-model-semantics/v1"
    assert "id" not in semantic_projection(one.model)["variables"][0]


def test_projection_is_stable_across_fresh_processes(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    source = root / "input/gnn_files/discrete/simple_mdp.md"
    read_digest = (
        "import sys\n"
        "from gnn.parsers import GNNParsingSystem\n"
        "from gnn.parsers.model_semantics import semantic_digest\n"
        "parsed = GNNParsingSystem().parse_file(sys.argv[1])\n"
        "assert parsed.success, parsed.errors\n"
        "print(semantic_digest(parsed.model))\n"
    )
    digests = [
        subprocess.check_output(
            [sys.executable, "-B", "-c", read_digest, str(source)],
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
            cwd=tmp_path,
        ).strip()
        for seed in ("1", "59")
    ]
    assert digests[0] == digests[1]
    assert len(digests[0]) == 64


@pytest.mark.parametrize(
    ("field", "alter"),
    [
        ("equations", lambda node: setattr(node.equations[0], "content", "a=b+1")),
        (
            "time_specification",
            lambda node: setattr(node.time_specification, "step_size", 2.0),
        ),
        ("connections", lambda node: node.connections[0].source_variables.reverse()),
        (
            "parameters",
            lambda node: setattr(
                node.parameters[0], "value", [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
            ),
        ),
        (
            "extensions",
            lambda node: node.extensions["model_options"].update(approved=0),
        ),
    ],
)
def test_typed_semantic_mutations_change_digest_and_report_field(
    field: str, alter: Any, tmp_path: Path
) -> None:
    original = model()
    changed = deepcopy(original)
    changed.variables.reverse()
    assert semantic_digest(original) == semantic_digest(changed)
    alter(changed)

    tester = GNNRoundTripTester(temp_dir=tmp_path)
    row = RoundTripResult(target_format=GNNFormat.JSON)
    tester._record_semantic_verdict(original, changed, row)

    assert row.verdict == "lossy"
    assert row.semantic_differences == [field]
    assert row.semantic_sha256_original != row.semantic_sha256_converted
    report = ComprehensiveTestReport(round_trip_results=[row])
    text = RoundTripReportMixin().generate_report(report)
    assert "**Semantic projections verified:** 0/1" in text
    assert f"**Changed semantic fields:** {field}" in text


def test_actual_json_round_trip_reports_verified(tmp_path: Path) -> None:
    tester = GNNRoundTripTester(temp_dir=tmp_path)
    row = tester._test_round_trip(model(), GNNFormat.JSON)
    assert row.success, (row.errors, row.warnings)
    assert row.verdict == "verified", row.semantic_differences
    assert (
        row.semantic_sha256_original
        == row.semantic_sha256_converted
        == semantic_digest(model())
    )


def test_missing_reparser_cannot_report_success(tmp_path: Path) -> None:
    tester = GNNRoundTripTester(temp_dir=tmp_path)
    assert tester.parsing_system is not None
    tester.parsing_system.parsers.pop(GNNFormat.JSON)
    row = tester._test_round_trip(model(), GNNFormat.JSON)
    assert row.verdict == "unavailable"
    assert not row.success
    assert not row.semantic_sha256_converted
