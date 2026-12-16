"""The batch and single-document APIs accept only current bridge receipts."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from gnn.execute.lean import lean_runner


def receipt_for(document: Path, family: str = "finite") -> dict:
    return {
        "schema_version": 2,
        "document": sha256(document.read_bytes()).hexdigest(),
        "model_family": family,
        "extracted_family": family,
        "toolchain": {"lean": "Lean 4"},
        "status": "ok",
        "warnings": [],
    }


@pytest.fixture
def wire_bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(lean_runner, "resolve_fep_formal_root", lambda: tmp_path)
    monkeypatch.setattr(lean_runner, "fep_bridge_executable", lambda _: "fep-formal")
    monkeypatch.setattr(
        lean_runner,
        "fep_runtime_invocation",
        lambda _root, arguments: lean_runner.FepRuntimeInvocation(tuple(arguments), {}),
    )

    def wire(writer, **envelope_overrides):
        def run(command, **_kwargs):
            document = Path(command[command.index("--document") + 1])
            receipt = Path(command[command.index("--receipt") + 1])
            family = command[command.index("--model") + 1]
            assert document != receipt
            writer(document, receipt, family)
            return {
                "success": True,
                "return_code": 0,
                "stderr": "",
                "stdout": "",
            } | envelope_overrides

        monkeypatch.setattr(lean_runner, "run_subprocess_envelope", run)

    return wire


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "decode",
        "duplicate",
        "not_object",
        "schema",
        "sha256",
        "requested",
        "extracted",
        "failed",
        "skipped",
        "warnings",
        "toolchain",
        "document_changed",
    ],
)
def test_zero_exit_requires_a_current_valid_receipt(
    tmp_path, lean_checkout, wire_bridge, defect
):
    document = tmp_path / "sample.md"
    document.write_bytes(b"## GNNSection\n")
    final = tmp_path / "report.json"
    previous = json.dumps(receipt_for(document))
    final.write_text(previous)

    def write(source, path, family):
        payload = receipt_for(source, family)
        changes = {
            "schema": {"schema_version": 2.0},
            "sha256": {"document": "0" * 64},
            "requested": {"model_family": "continuous"},
            "extracted": {"extracted_family": "continuous"},
            "failed": {"status": "failed"},
            "skipped": {"status": "skipped"},
            "warnings": {"warnings": ["A bridge warning"]},
            "toolchain": {"toolchain": "Lean 4"},
        }
        encoded = json.dumps(payload | changes.get(defect, {}))
        if defect == "missing":
            return
        if defect == "document_changed":
            source.write_bytes(b"## GNNSection\nchanged\n")
        raw = {
            "decode": b"\xff",
            "duplicate": b'{"status":"failed",' + encoded[1:].encode(),
            "not_object": b"[]",
        }.get(defect, encoded.encode())
        path.write_bytes(raw)

    wire_bridge(write)
    result = lean_runner.verify_document(document, final, gnn_root=lean_checkout)
    assert result["success"] is False
    assert result["receipt_error"]
    assert final.read_text() == previous


def test_fresh_receipt_replaces_last_result_and_can_allow_warnings(
    tmp_path, lean_checkout, wire_bridge
):
    document = tmp_path / "sample.md"
    document.write_bytes(b"## GNNSection\n")
    final = tmp_path / "report.json"
    final.write_text(json.dumps(receipt_for(document) | {"document": "0" * 64}))
    payload = receipt_for(document, "continuous") | {"warnings": ["Advisory"]}

    def write(_source, path, _family):
        assert not path.exists()
        path.write_text(json.dumps(payload))

    wire_bridge(write)
    result = lean_runner.verify_document(
        document,
        final,
        model="continuous",
        fail_on_warnings=False,
        gnn_root=lean_checkout,
    )

    assert result["success"] is True
    assert result["receipt"] == json.loads(final.read_text()) == payload
    assert sorted(tmp_path.iterdir()) == [final, document]


@pytest.mark.parametrize(
    "options", [{"cancelled": True}, {"success": False, "return_code": 9}]
)
def test_failure_even_with_fresh_valid_bytes(
    tmp_path, lean_checkout, wire_bridge, options
):
    document = tmp_path / "sample.md"
    document.touch()
    final = tmp_path / "report.json"
    wire_bridge(
        lambda source, path, family: path.write_text(
            json.dumps(receipt_for(source, family))
        ),
        **options,
    )
    result = lean_runner.verify_document(document, final, gnn_root=lean_checkout)
    assert result["success"] is False
    if "cancelled" in options:
        assert result["cancelled"] is True
    assert not final.exists()


def test_recursive_batch_preserves_unique_names_and_keeps_same_stem_receipts(
    tmp_path, lean_checkout, wire_bridge
):
    target = tmp_path / "inputs"
    documents = [
        target / path
        for path in ("a/shared.md", "b/shared.md", "b/shared.lean", "unique.md")
    ]
    for path in documents:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"## GNNSection\n{path.relative_to(target)}\n")
    wire_bridge(
        lambda document, path, family: path.write_text(
            json.dumps(receipt_for(document, family))
        )
    )

    output = tmp_path / "receipts"
    assert lean_runner.run_lean_scripts(target, output, gnn_root=lean_checkout) is True
    receipts = sorted(output.rglob("*-receipt.json"))
    assert len(receipts) == len(documents)
    assert (output / "unique-receipt.json").is_file()
    assert {json.loads(path.read_text())["document"] for path in receipts} == {
        receipt_for(document)["document"] for document in documents
    }
    assert lean_runner.run_lean_scripts(target, output, gnn_root=lean_checkout) is True
    assert sorted(output.rglob("*-receipt.json")) == receipts


@pytest.mark.parametrize(
    "destination_type", ["document", "hardlink", "symlink", "unrelated"]
)
def test_publish_destination_cannot_clobber_other_inputs(
    tmp_path, lean_checkout, wire_bridge, destination_type
):
    document = tmp_path / "sample.md"
    document.write_bytes(b"## GNNSection\n")
    destination = tmp_path / "report.json"
    if destination_type == "document":
        destination = document
    elif destination_type == "hardlink":
        destination.hardlink_to(document)
    elif destination_type == "symlink":
        destination.symlink_to(document)
    else:
        destination.write_bytes(b'{"pin": "fixture"}')

    def unexpected_bridge(*_args):
        pytest.fail("destination should be rejected before dispatch")

    wire_bridge(unexpected_bridge)
    prior = destination.read_bytes()
    record = lean_runner.verify_document(document, destination, gnn_root=lean_checkout)
    assert record["success"] is False
    assert destination.read_bytes() == prior


def test_latest_checked_receipt_without_publishing(
    tmp_path, lean_checkout, wire_bridge
):
    source = tmp_path / "sample.md"
    source.touch()
    wire_bridge(
        lambda document, path, family: path.write_text(
            json.dumps(receipt_for(document, family))
        )
    )
    record = lean_runner.verify_document(source, gnn_root=lean_checkout)
    assert record["success"] is True
    assert record["receipt"] == receipt_for(source)
    assert list(tmp_path.iterdir()) == [source]


def test_batch_rejects_linked_managed_receipt_directory(
    tmp_path, lean_checkout, wire_bridge
):
    target = tmp_path / "inputs"
    for relative in ("a/shared.md", "b/shared.md"):
        document = target / relative
        document.parent.mkdir(parents=True)
        document.write_text("## GNNSection\n")
    output = tmp_path / "reports"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (output / "by-path").symlink_to(outside, target_is_directory=True)

    def unexpected_bridge(*_args):
        pytest.fail("a linked receipt directory must fail before any dispatch")

    wire_bridge(unexpected_bridge)
    assert lean_runner.run_lean_scripts(target, output, gnn_root=lean_checkout) is False
    assert not list(outside.iterdir())
