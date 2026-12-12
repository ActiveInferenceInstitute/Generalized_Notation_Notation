"""``gnn.model_record``: one deterministic record per model for consumers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from gnn.model_record import (
    RECORD_SCHEMA,
    gnn_identity,
    main,
    model_record_schema,
    read_model,
)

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


@pytest.mark.parametrize(
    ("source", "fixture", "expected_exit"),
    [
        ("input/gnn_files/discrete/simple_mdp.md", "compliant.json", 0),
        ("examples/model_records/incomplete.md", "noncompliant.json", 1),
    ],
)
def test_published_records_match_the_reader(
    source: str, fixture: str, expected_exit: int, capsys: pytest.CaptureFixture[str]
) -> None:
    validator = Draft202012Validator(model_record_schema())
    validator.check_schema(validator.schema)
    assert main([str(REPO / source)]) == expected_exit
    live = json.loads(capsys.readouterr().out)
    published = json.loads((REPO / "examples/model_records" / fixture).read_text())
    for record in (live, published):
        validator.validate(record)
    # Pins, ontology releases and software versions identify each producing
    # environment. Compare the source-bound observations independently.
    for field in (
        "source",
        "model",
        "compliance",
        "typecheck",
        "compliant",
        "model_kinds",
    ):
        assert live[field] == published[field]
    assert (
        live["extraction"]["matrix_provenance"]
        == published["extraction"]["matrix_provenance"]
    )


def test_record_schema_detects_wrong_digest_missing_gate_and_inconsistent_verdict() -> (
    None
):
    validator = Draft202012Validator(model_record_schema())
    record = read_model(ACTINF)
    validator.validate({**record, "future_optional_field": None})
    assert not validator.is_valid({**record, "schema": "gnn-model-record/v2"})
    assert not validator.is_valid(
        {**record, "source": {**record["source"], "sha256": "ab"}}
    )
    assert not validator.is_valid({**record, "typecheck": {"valid": True}})
    assert not validator.is_valid({**record, "compliant": False})


def test_read_errors_are_separate_from_the_record_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    validator = Draft202012Validator(model_record_schema())
    missing = json.loads((REPO / "examples/model_records/unreadable.json").read_text())
    assert not validator.is_valid(missing)
    path = tmp_path / "invalid.md"
    path.write_bytes(bytes([255]))
    assert main([str(path)]) == 1
    error = json.loads(capsys.readouterr().out)
    assert error["status"] == missing["status"] == "error"
    assert error["error"]["type"] == "UnicodeDecodeError"
    assert not validator.is_valid(error)


def test_shadowed_wheel_does_not_identify_a_source_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib.metadata import Distribution

    import gnn

    info = tmp_path / "generalized_notation_notation-0.0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Name: generalized-notation-notation\nVersion: 0.0.1\n"
    )
    (info / "direct_url.json").write_text(
        '{"vcs_info":{"commit_id":"different-build"}}'
    )
    monkeypatch.setattr(
        "gnn.model_record.metadata.distribution", lambda _: Distribution.at(info)
    )
    assert gnn_identity() == {"version": gnn.__version__, "commit": None}


def test_public_extractor_resolves_per_tensor_axis_declarations() -> None:
    from gnn.extract import pomdp_extractor

    assert "declared_b_order" in pomdp_extractor.__all__
    parameters = {
        "b_tensor_order": "action_next_previous",
        "b_tensor_order_f1": "next_previous_action",
    }
    assert (
        pomdp_extractor.declared_b_order(parameters)
        == "action_next_state_previous_state"
    )
    assert (
        pomdp_extractor.declared_b_order(parameters, name="B_f1")
        == "next_state_previous_state_action"
    )
    assert pomdp_extractor.declared_b_order({}) == ""
    with pytest.raises(ValueError, match="Unsupported declared B tensor order"):
        pomdp_extractor.declared_b_order({"b_tensor_order": "unknown"})


@pytest.mark.parametrize(
    ("origin", "commit"),
    [
        (
            {
                "url": "https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git",
                "vcs_info": {"vcs": "git", "commit_id": "a" * 40},
            },
            "a" * 40,
        ),
        (
            {
                "url": "https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git",
                "vcs_info": {"vcs": "git", "commit_id": "a" * 7},
            },
            None,
        ),
        (
            {
                "url": "https://github.com/Other/Generalized_Notation_Notation.git",
                "vcs_info": {"vcs": "git", "commit_id": "a" * 40},
            },
            None,
        ),
        ({"url": "file:///release.whl", "archive_info": {}}, None),
    ],
)
def test_reader_commit_requires_owned_canonical_git_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin: dict[str, object],
    commit: str | None,
) -> None:
    from importlib.metadata import Distribution

    import gnn
    from gnn import model_record

    class InstalledReader(Distribution):
        def locate_file(self, path: str) -> Path:
            if path == "gnn/model_record.py":
                return Path(model_record.__file__)
            return tmp_path / path

        def read_text(self, filename: str) -> str | None:
            if filename == "direct_url.json":
                return json.dumps(origin)
            return f"Name: {model_record.DISTRIBUTION}\nVersion: {gnn.__version__}\n"

    monkeypatch.setattr(
        model_record.metadata, "distribution", lambda _: InstalledReader()
    )
    assert gnn_identity() == {"version": gnn.__version__, "commit": commit}


def test_strict_cli_checks_exact_reader_pair_before_processing_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import gnn

    expected_commit = "a" * 40
    profile = [
        "--expected-version",
        gnn.__version__,
        "--expected-commit",
        expected_commit,
    ]
    monkeypatch.setattr(
        "gnn.model_record.gnn_identity",
        lambda: {"version": gnn.__version__, "commit": expected_commit},
    )
    assert main([str(ACTINF), "--compact", *profile]) == 0
    assert json.loads(capsys.readouterr().out)["gnn"]["commit"] == expected_commit

    monkeypatch.setattr(
        "gnn.model_record.gnn_identity",
        lambda: {"version": gnn.__version__, "commit": None},
    )
    assert main(["not-opened.md", *profile]) == 1
    assert (
        json.loads(capsys.readouterr().out)["error"]["type"] == "ReaderIdentityMismatch"
    )
