"""``gnn.model_record``: one deterministic record per model for consumers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gnn.model_record import RECORD_SCHEMA, main, read_model

REPO = Path(__file__).resolve().parents[2]
ACTINF = REPO / "input" / "gnn_files" / "discrete" / "actinf_pomdp_agent.md"

PARTIAL = """## GNNSection
ActInfPOMDP

## ModelName
Partial

## StateSpaceBlock
s[2,1,type=float]

## Lab Binding
step: incubate
temperature: 37
"""


def test_exemplar_record_is_compliant_and_classified() -> None:
    record = read_model(ACTINF)
    assert record["schema"] == RECORD_SCHEMA
    assert record["compliant"] is True
    assert record["compliance"] == {"valid": True, "errors": []}
    assert record["typecheck"]["valid"] is True
    assert record["model_kinds"] == ["flat"]
    assert record["model_kinds_error"] is None
    assert record["parse"]["success"] is True
    digest = hashlib.sha256(ACTINF.read_bytes()).hexdigest()
    assert record["source"]["sha256"] == f"sha256:{digest}"

    model = record["model"]
    assert model["name"] == "Active Inference POMDP Agent"
    assert model["gnn_section"] == "ActInfPOMDP"
    names = {var["name"]: var for var in model["variables"]}
    assert names["A"]["declaration"] is not None
    assert names["A"]["declaration"].startswith("3,3")
    assert model["section_order"][0] == "GNNSection"
    assert set(model["sections"]).isdisjoint(
        {"StateSpaceBlock", "Connections", "InitialParameterization"}
    )
    assert "Footer" in model["sections"]
    assert record["extraction"]["gnn_section"] == "ActInfPOMDP"
    ontology = record["ontology_resolution"]
    assert ontology is not None
    assert {"release", "sha256", "pin_commit", "verified", "labels"} <= set(ontology)
    assert ontology["labels"]["TransitionMatrix"]["status"]


def test_record_is_deterministic_and_json() -> None:
    first = read_model(ACTINF)
    second = read_model(ACTINF)
    assert first == second
    text = json.dumps(first, sort_keys=True, allow_nan=False)
    assert "created_at" not in text
    assert "modified_at" not in text


def test_partial_model_fails_the_compliance_gate(tmp_path: Path) -> None:
    path = tmp_path / "partial.md"
    path.write_text(PARTIAL, encoding="utf-8")
    record = read_model(path)
    assert record["compliant"] is False
    errors = record["compliance"]["errors"]
    assert errors == sorted(errors)
    assert "Required section missing: Connections" in errors
    # Custom sections survive verbatim for a consumer that writes them back.
    assert record["model"]["sections"]["Lab Binding"].splitlines() == [
        "step: incubate",
        "temperature: 37",
    ]


def test_cli_prints_only_the_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(ACTINF), "--compact"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert json.loads(out)["schema"] == RECORD_SCHEMA

    partial = tmp_path / "partial.md"
    partial.write_text(PARTIAL, encoding="utf-8")
    assert main([str(partial)]) == 1
    assert json.loads(capsys.readouterr().out)["compliant"] is False


def test_cli_reports_an_unreadable_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(tmp_path / "missing.md")]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["error"]["type"] == "FileNotFoundError"
