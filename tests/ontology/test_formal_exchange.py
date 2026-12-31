"""Exercise the GNN-owned comparison using the real survey, pin and exported IDs."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from typing import Any

import pytest

from gnn.ontology import bridge
from gnn.ontology.exchange import LabelDifference, compare_exchange, main


@pytest.fixture
def exchange() -> dict[str, Any]:
    """Build the GNN projection locally. Payloads outside its scope stay opaque."""
    copy = json.loads(bridge.ontology_bridge_path().read_bytes())
    pin = bridge.load_ontology_pin()
    vocabulary = bridge.ontology_dir() / "act_inf_ontology_terms.json"
    return {
        "schema": "active-inference-ontology/formal-exchange/v1",
        "owners_sha256": {
            pin["path"]: pin["sha256"],
            "ontology.source.json": pin["sourceSha256"],
            "ontology.json": pin["exportSha256"],
        },
        "release": copy["release"],
        "gnn": {
            "revision": "fe5f9cc0d717e71e3855e0029843da4cc98ef3d4",
            "vocabulary_sha256": sha256(vocabulary.read_bytes()).hexdigest(),
            "declared": {label: row["id"] for label, row in copy["declared"].items()},
        },
        "terms": {"term-action": copy["terms"]["Action"]},
        "convention": {"cost": "minimize"},
        "examples": {"binary": {}},
    }


def _write(folder: Path, document: dict[str, Any]) -> Path:
    path = folder / "formal-exchange.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_compares_survey_only_and_preserves_input(
    tmp_path: Path, exchange: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, exchange)
    raw = path.read_bytes()
    result = compare_exchange(path)
    assert result.matches
    assert result.exchange_sha256 == sha256(raw).hexdigest()
    assert result.declared_revision == exchange["gnn"]["revision"]
    assert result.ontology_commit == bridge.load_ontology_pin()["commit"]
    assert result.pinned_labels == result.candidate_labels == 64
    assert result.pinned_resolved == result.candidate_resolved == 17
    assert main([str(path)]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["matches"] is True
    assert output.err == ""
    assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]


def test_diff_distinguishes_missing_null_and_changed_ids(
    tmp_path: Path, exchange: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    labels = exchange["gnn"]["declared"]
    labels["Action"] = "term-observation"
    del labels["ActionFactor1"]
    labels["NewLabel"] = None
    labels["BetaParameter"] = "term-action"
    labels["LikelihoodMatrix"] = None
    labels["PriorOverHiddenStates"] = None
    path = _write(tmp_path, exchange)
    result = compare_exchange(path)
    assert not result.matches
    assert result.provenance_mismatches == ()
    assert result.differences == (
        LabelDifference("Action", "changed", "term-action", "term-observation"),
        LabelDifference("ActionFactor1", "missing", None, None),
        LabelDifference("BetaParameter", "changed", None, "term-action"),
        LabelDifference("LikelihoodMatrix", "changed", "term-likelihood", None),
        LabelDifference("NewLabel", "unexpected", None, None),
        LabelDifference("PriorOverHiddenStates", "changed", "term-prior", None),
    )
    assert main([str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["matches"] is False
    exchange["gnn"]["declared"] = dict(reversed(labels.items()))
    assert (
        compare_exchange(_write(tmp_path, exchange)).differences == result.differences
    )


def test_revision_is_metadata_and_id_changes_preserve_counts(
    tmp_path: Path, exchange: dict[str, Any]
) -> None:
    exchange["gnn"]["revision"] = "0" * 40
    report = compare_exchange(_write(tmp_path, exchange))
    assert report.matches and report.declared_revision == "0" * 40
    exchange["gnn"]["declared"]["Action"] = "term-unpublished-action"
    report = compare_exchange(_write(tmp_path, exchange))
    assert report.pinned_resolved == report.candidate_resolved
    assert report.differences == (
        LabelDifference("Action", "changed", "term-action", "term-unpublished-action"),
    )


def test_drift_with_equal_counts_and_ids(
    tmp_path: Path, exchange: dict[str, Any]
) -> None:
    exchange["release"]["version"] = "v6"
    exchange["gnn"]["vocabulary_sha256"] = "f" * 64
    del exchange["owners_sha256"]["ontology.json"]
    exchange["owners_sha256"]["GNN/act_inf_ontology_terms.json"] = "0" * 64
    exchange["owners_sha256"]["ontology.source.json"] = "1" * 64
    result = compare_exchange(_write(tmp_path, exchange))
    assert not result.matches
    assert result.differences == ()
    assert result.provenance_mismatches == (
        "gnn.vocabulary_sha256",
        "owners_sha256.GNN/act_inf_ontology_terms.json",
        "owners_sha256.ontology.json",
        "owners_sha256.ontology.source.json",
        "release",
    )


@pytest.mark.parametrize(
    "token",
    [
        "Action",
        "obo:ACTO_000001",
        "term-action\n",
        "term-",
        "term--action",
        True,
        0,
        {},
        ["term-action"],
    ],
)
def test_only_ids_and_null(
    tmp_path: Path, exchange: dict[str, Any], token: object
) -> None:
    exchange["gnn"]["declared"]["Action"] = token
    with pytest.raises(ValueError, match="identifier for 'Action'"):
        compare_exchange(_write(tmp_path, exchange))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("gnn", "revision", "0" * 39),
        ("gnn", "vocabulary_sha256", "a" * 64 + "\n"),
        ("gnn", "declared", {}),
        ("gnn", "labels", {}),
        ("release", "date", "2023-02-29"),
        ("owners_sha256", "../owner", "1" * 64),
        ("owners_sha256", "ontology.json", 7),
    ],
)
def test_invalid_envelope(
    tmp_path: Path, exchange: dict[str, Any], section: str, key: str, value: object
) -> None:
    exchange[section][key] = value
    with pytest.raises(ValueError):
        compare_exchange(_write(tmp_path, exchange))


@pytest.mark.parametrize(
    "key", ["", " Action", "Action\n", "ACtion", "action", "Missing-Token"]
)
def test_invalid_and_ambiguous_labels(
    tmp_path: Path, exchange: dict[str, Any], key: str
) -> None:
    exchange["gnn"]["declared"][key] = "term-action"
    with pytest.raises(ValueError, match="label"):
        compare_exchange(_write(tmp_path, exchange))


def test_wrong_schema_and_extra_fields(
    tmp_path: Path, exchange: dict[str, Any]
) -> None:
    exchange["schema"] = "active-inference-ontology/formal-exchange/v2"
    with pytest.raises(ValueError, match="schema"):
        compare_exchange(_write(tmp_path, exchange))
    exchange["undocumented"] = {}
    with pytest.raises(ValueError, match="exchange object"):
        compare_exchange(_write(tmp_path, exchange))


def test_duplicate_key_after_unescaping(
    tmp_path: Path, exchange: dict[str, Any]
) -> None:
    path = _write(tmp_path, exchange)
    raw = path.read_bytes().replace(b'"Action":', b'"\\u0041ction": null, "Action":')
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="duplicate JSON key 'Action'"):
        compare_exchange(path)


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b"[]",
        b'{"gnn":NaN}',
        b'{"x":1e500}',
        b"[" * 3000 + b"]" * 3000,
        b" " * 262145,
    ],
)
def test_cli_rejects_invalid_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], raw: bytes
) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(raw)
    assert main([str(path)]) == 2
    error = capsys.readouterr()
    assert error.out == ""
    assert error.err.startswith("exchange error:")


@pytest.fixture
def local_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for source in (
        bridge.ontology_pin_path(),
        bridge.ontology_bridge_path(),
        bridge.ontology_dir() / "act_inf_ontology_terms.json",
    ):
        copyfile(source, tmp_path / source.name)
    monkeypatch.setattr(bridge, "ontology_dir", lambda: tmp_path)


@pytest.mark.usefixtures("local_package")
@pytest.mark.parametrize(
    ("section", "key", "value", "reason"),
    [
        ("source", "sha256", "0" * 64, "source digest"),
        ("export", "sha256", "0" * 64, "export digest"),
        ("counts", "declaredLabels", 63, "counts.declaredLabels"),
        (None, "schema", "unsupported/v2", "unsupported ontology bridge schema"),
    ],
    ids=["source", "export", "counts", "schema"],
)
def test_verification_ignores_cached_bridge_after_repin(
    tmp_path: Path,
    exchange: dict[str, Any],
    section: str | None,
    key: str,
    value: str | int,
    reason: str,
) -> None:
    copy = bridge.ontology_bridge_path()
    bridge.load_ontology_bridge(str(copy))
    assert compare_exchange(_write(tmp_path, exchange)).matches

    # The new bytes match both external hashes but fail an internal check.
    payload = json.loads(copy.read_bytes())
    target = payload if section is None else payload[section]
    target[key] = value
    copy.write_text(json.dumps(payload), encoding="utf-8")
    pin = bridge.load_ontology_pin()
    pin["sha256"] = sha256(copy.read_bytes()).hexdigest()
    bridge.ontology_pin_path().write_text(json.dumps(pin), encoding="utf-8")
    exchange["owners_sha256"][pin["path"]] = pin["sha256"]

    with pytest.raises(ValueError, match=reason):
        compare_exchange(_write(tmp_path, exchange))
    summary = bridge.verify_ontology_pin()
    assert not summary["verified"]
    assert any(reason in error for error in summary["errors"])


@pytest.mark.usefixtures("local_package")
def test_checks_actual_packaged_data(tmp_path: Path, exchange: dict[str, Any]) -> None:
    path = _write(tmp_path, exchange)
    assert compare_exchange(path).matches

    pin_file = bridge.ontology_pin_path()
    pin_bytes = pin_file.read_bytes()
    pin_file.write_bytes(b'{"release":"v0",' + pin_bytes[1:])
    with pytest.raises(ValueError, match="duplicate JSON key"):
        compare_exchange(path)
    pin_file.write_bytes(pin_bytes)

    survey = tmp_path / "act_inf_ontology_terms.json"
    raw = survey.read_bytes()
    labels = json.loads(raw)
    del labels["Action"]
    survey.write_text(json.dumps(labels), encoding="utf-8")
    with pytest.raises(ValueError, match="declared vocabulary"):
        compare_exchange(path)
    survey.write_bytes(raw)

    copy = bridge.ontology_bridge_path()
    payload = json.loads(copy.read_bytes())
    payload["declared"]["Action"]["id"] = "term-observation"
    copy.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid ontology pin"):
        compare_exchange(path)
    pin = bridge.load_ontology_pin()
    pin["sha256"] = sha256(copy.read_bytes()).hexdigest()
    bridge.ontology_pin_path().write_text(json.dumps(pin), encoding="utf-8")
    with pytest.raises(ValueError, match="published term"):
        compare_exchange(path)
