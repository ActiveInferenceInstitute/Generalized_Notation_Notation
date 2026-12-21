"""Published run receipt schemas validate the documents a real run writes.

A consolidated single-step run produces the execution summary, the manifest
index and the replay receipt; each must validate against its published JSON
Schema (``gnn.pipeline.receipt_schemas``). The failed-evidence index written
by ``record_failed_evidence`` validates as the failed variant. Mutated
documents are rejected, so the schemas are not vacuous.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from gnn.pipeline import run_pipeline
from gnn.pipeline.finalization import record_failed_evidence
from gnn.pipeline.receipt_schemas import (
    MANIFEST_INDEX_SCHEMA_VERSION,
    READABLE_MANIFEST_INDEX_VERSIONS,
    RECEIPT_SCHEMA_FILES,
    RENDER_PROCESSING_SUMMARY_SCHEMA,
    RUN_REPLAY_SCHEMA,
    receipt_schema,
    receipt_schema_ids,
    summary_sha256,
)
from gnn.pipeline.run_manifest import replay_run_manifest

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "input" / "gnn_files" / "discrete" / "simple_mdp.md"


def _validator(name: str) -> Draft202012Validator:
    schema = receipt_schema(name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _errors(name: str, document: Any) -> list[str]:
    return [error.message for error in _validator(name).iter_errors(document)]


@pytest.fixture(scope="module")
def real_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    workspace = tmp_path_factory.mktemp("receipt-schema-run")
    source = workspace / "source"
    source.mkdir()
    shutil.copyfile(MODEL, source / MODEL.name)
    output = workspace / "output"
    outcome = run_pipeline(
        target_dir=source,
        output_dir=output,
        steps=["3"],
        strict=False,
        consolidated_steps=True,
    )
    assert outcome["success"], outcome
    summary = json.loads(Path(outcome["summary_file"]).read_text(encoding="utf-8"))
    index = json.loads(
        (output / "v3_run_manifest" / "index.json").read_text(encoding="utf-8")
    )
    receipt = replay_run_manifest(output, expected_run_id=summary["run_id"])
    return {"output": output, "summary": summary, "index": index, "receipt": receipt}


def test_schema_files_are_valid_draft_2020_12_with_distinct_ids() -> None:
    for name in RECEIPT_SCHEMA_FILES:
        Draft202012Validator.check_schema(receipt_schema(name))
    ids = receipt_schema_ids()
    assert set(ids) == set(RECEIPT_SCHEMA_FILES)
    assert len(set(ids.values())) == len(ids)
    marker = receipt_schema("render_processing_summary")["properties"]["schema"][
        "const"
    ]
    assert (
        marker == RENDER_PROCESSING_SUMMARY_SCHEMA == "gnn.render_processing_summary/v1"
    )
    with pytest.raises(KeyError):
        receipt_schema("no_such_receipt")


def test_real_summary_identity_validates(real_run: dict[str, Any]) -> None:
    summary = real_run["summary"]
    assert _errors("run_summary_identity", summary) == []
    assert summary["overall_status"] == "SUCCESS"
    assert [step["script_name"] for step in summary["steps"]] == ["3_gnn.py"]


def test_real_manifest_index_validates_and_binds_the_summary(
    real_run: dict[str, Any],
) -> None:
    index = real_run["index"]
    assert _errors("run_manifest_index", index) == []
    assert index["schema_version"] == MANIFEST_INDEX_SCHEMA_VERSION
    assert MANIFEST_INDEX_SCHEMA_VERSION in READABLE_MANIFEST_INDEX_VERSIONS
    provenance = index["provenance"]
    assert provenance["mode"] == "summary"
    assert provenance["summary_sha256"] == summary_sha256(real_run["summary"])
    assert provenance["run_id"] == real_run["summary"]["run_id"]
    assert index["stream_count"] == len(index["manifests"]) > 0


def test_real_replay_receipt_validates(real_run: dict[str, Any]) -> None:
    receipt = real_run["receipt"]
    assert _errors("run_replay", receipt) == []
    assert receipt["schema"] == RUN_REPLAY_SCHEMA
    assert receipt["run_id"] == real_run["summary"]["run_id"]
    assert receipt["run_hash"] == real_run["summary"]["run_hash"]
    assert receipt["evidence_mode"] == "summary"


def test_cli_replay_envelope_carries_a_valid_receipt(
    real_run: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    from gnn.cli import main

    run_id = real_run["summary"]["run_id"]
    code = main(
        [
            "replay",
            "--output-dir",
            str(real_run["output"]),
            "--expected-run-id",
            run_id,
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    assert code == 0
    assert envelope["status"] == "success"
    assert _errors("run_replay", envelope["data"]) == []
    assert envelope["data"] == real_run["receipt"]


def test_directory_evidence_index_and_receipt_validate(
    real_run: dict[str, Any], tmp_path: Path
) -> None:
    """A run directory without an execution summary replays in directory mode."""
    from gnn.pipeline.run_manifest import emit_run_manifests

    output = tmp_path / "output"
    shutil.copytree(real_run["output"] / "3_gnn_output", output / "3_gnn_output")
    emit_run_manifests(output)
    index = json.loads(
        (output / "v3_run_manifest" / "index.json").read_text(encoding="utf-8")
    )
    assert index["provenance"] == {"mode": "directories"}
    assert _errors("run_manifest_index", index) == []
    receipt = replay_run_manifest(output)
    assert receipt["evidence_mode"] == "directories"
    assert receipt["run_id"] is None
    assert _errors("run_replay", receipt) == []


def test_real_failed_evidence_index_validates(
    real_run: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "output"
    shutil.copytree(real_run["output"], output)
    summary = copy.deepcopy(real_run["summary"])
    summary["overall_status"] = "FAILED"
    summary["error"] = "terminal evidence was not accepted"
    summary["evidence_integrity"] = {"status": "failed", "source_count": 1}
    record_failed_evidence(output, summary)
    index = json.loads(
        (output / "v3_run_manifest" / "index.json").read_text(encoding="utf-8")
    )
    assert index["verification_status"] == "FAILED"
    assert _errors("run_manifest_index", index) == []
    assert _errors("run_summary_identity", summary) == []


@pytest.mark.parametrize(
    ("name", "key", "mutation"),
    [
        ("run_replay", "receipt", {"schema": "gnn.run_replay/v2"}),
        ("run_replay", "receipt", {"trace_sha256": "not-a-digest"}),
        ("run_replay", "receipt", {"evidence_mode": "directories"}),
        ("run_replay", "receipt", {"unexpected": True}),
        ("run_manifest_index", "index", {"schema_version": "3.1"}),
        ("run_manifest_index", "index", {"stream_count": -1}),
        ("run_manifest_index", "index", {"provenance": {"mode": "summary"}}),
        ("run_summary_identity", "summary", {"overall_status": "DONE"}),
        ("run_summary_identity", "summary", {"run_id": ""}),
        ("run_summary_identity", "summary", {"run_session_sha256": "abc"}),
    ],
)
def test_mutated_documents_are_rejected(
    real_run: dict[str, Any], name: str, key: str, mutation: dict[str, Any]
) -> None:
    document = {**copy.deepcopy(real_run[key]), **mutation}
    assert _errors(name, document) != []


def test_receipt_reader_and_package_root_stay_standard_library() -> None:
    """The schema reader loads no runtime dependency of the pipeline."""
    import subprocess
    import sys

    probe = (
        "import json, sys\n"
        "import gnn.pipeline\n"
        "from gnn.pipeline.receipt_schemas import receipt_schema, summary_sha256\n"
        "receipt_schema('run_replay'); receipt_schema('render_processing_summary')\n"
        "summary_sha256({'run_id': 'x'})\n"
        "heavy = ('yaml', 'psutil', 'pydantic', 'numpy', 'jsonschema')\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
