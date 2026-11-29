"""Regression tests for the canonical ``FEP.GnnDocument`` Lean serializer.

The serializer must emit the frozen 13-section inventory in canonical rank
order (``fep_formal/src/fep_formal/formal/gnn_document.lean``) and a round-trip
``-- MODEL_DATA:`` payload carrying the canonical typed keys.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from gnn.parsers.common import (
    Connection,
    ConnectionType,
    DataType,
    GNNInternalRepresentation,
    OntologyMapping,
    Parameter,
    Variable,
    VariableType,
)
from gnn.parsers.lean_parser import LeanGNNParser
from gnn.parsers.lean_serializer import LeanSerializer

#: Frozen section kinds in canonical rank order.
SECTION_KINDS = (
    "gnnSection",
    "gnnVersionAndFlags",
    "modelName",
    "modelAnnotation",
    "stateSpaceBlock",
    "connections",
    "initialParameterization",
    "equations",
    "time",
    "actInfOntologyAnnotation",
    "modelParameters",
    "footer",
    "signature",
)


def _finite_fixture() -> GNNInternalRepresentation:
    model = GNNInternalRepresentation(
        model_name="Test Model", annotation="fixture", version="1.0"
    )
    model.variables = [
        Variable(
            name="s",
            var_type=VariableType.HIDDEN_STATE,
            dimensions=[2, 1],
            data_type=DataType.FLOAT,
        ),
        Variable(
            name="A",
            var_type=VariableType.LIKELIHOOD_MATRIX,
            dimensions=[2, 2],
            data_type=DataType.FLOAT,
        ),
    ]
    model.connections = [
        Connection(
            source_variables=["A"],
            target_variables=["s"],
            connection_type=ConnectionType.DIRECTED,
            annotation="uses",
        )
    ]
    model.parameters = [
        Parameter(name="A", value="{\n  (0.5, 0.5),\n  (0.5, 0.5)\n}"),
        Parameter(name="num_hidden_states", value=2),
    ]
    return model


def test_lean_serializer_emits_canonical_section_inventory() -> None:
    document = LeanSerializer().serialize(_finite_fixture())

    markers = [f"-- GnnSectionKind.{kind}" for kind in SECTION_KINDS]
    positions = [document.index(marker) for marker in markers]
    assert positions == sorted(positions), "sections out of canonical rank order"

    # Required kinds (GNN-E001) plus typed values for every section.
    for kind in (
        "gnnSection",
        "gnnVersionAndFlags",
        "modelName",
        "stateSpaceBlock",
        "connections",
    ):
        assert f"def _{kind} : GnnSection :=" in document

    # GnnParamEntry-shaped payloads with verbatim brace strings.
    assert '{ varName := "A", payload := "' in document
    assert "GnnDim.lit 2" in document
    assert "GnnDim.lit 1" in document
    assert "ConnKind.directed" in document

    # The aggregate document assembles every section.
    assert "def document : GnnDocument :=" in document
    for kind in SECTION_KINDS:
        assert f"_{kind}" in document


def test_lean_serializer_model_data_canonical_schema() -> None:
    match = re.search(
        r"-- MODEL_DATA: (\{.+\})", LeanSerializer().serialize(_finite_fixture())
    )
    assert match is not None, "missing -- MODEL_DATA payload"
    data = json.loads(match.group(1))

    assert data["schema_version"] == 1
    assert data["model_family"] == "finite"
    assert [entry["decl"] for entry in data["state_spaces"]] == ["A", "s"]
    assert data["state_spaces"][0]["dims"] == [2, 2]
    assert data["state_spaces"][0]["value_type"] == "float"
    assert data["parameterizations"] == [
        {"var_name": "A", "payload": "{\n  (0.5, 0.5),\n  (0.5, 0.5)\n}"}
    ]
    assert data["ontology_bindings"] == []

    # Legacy keys survive for the shared strict round-trip path.
    assert data["model_name"] == "Test Model"
    assert len(data["variables"]) == 2
    assert data["connections"][0]["connection_type"] == "directed"


def test_lean_serializer_ontology_bindings_payload() -> None:
    model = _finite_fixture()
    model.ontology_mappings = [
        OntologyMapping(variable_name="A", ontology_term="LikelihoodMatrix")
    ]
    match = re.search(r"-- MODEL_DATA: (\{.+\})", LeanSerializer().serialize(model))
    assert match is not None
    data = json.loads(match.group(1))
    assert data["ontology_bindings"] == [{"var_name": "A", "term": "LikelihoodMatrix"}]


def test_lean_serializer_continuous_family_detection() -> None:
    model = _finite_fixture()
    model.variables.append(
        Variable(
            name="H",
            var_type=VariableType.OBSERVATION,
            dimensions=[2, 2],
            data_type=DataType.FLOAT,
        )
    )
    document = LeanSerializer().serialize(model)
    match = re.search(r"-- MODEL_DATA: (\{.+\})", document)
    assert match is not None
    assert json.loads(match.group(1))["model_family"] == "continuous"


def test_lean_parser_round_trips_model_data() -> None:
    document = LeanSerializer().serialize(_finite_fixture())
    result = LeanGNNParser().parse_string(document)

    assert result.success, result.errors
    assert result.model.model_name == "Test Model"
    assert [variable.name for variable in result.model.variables] == ["A", "s"]
    assert result.model.connections[0].source_variables == ["A"]
    assert result.model.parameters[0].name == "A"


@pytest.mark.toolchain
def test_native_lean_export_checks_body_independently_of_snapshot(
    tmp_path: Path,
) -> None:
    """Prove selected finite syntax properties against the pinned FEP AST."""
    lean_executable = os.environ.get("GNN_TEST_NATIVE_LEAN")
    fep_checkout = os.environ.get("GNN_TEST_FEP_ROOT")
    if lean_executable is None and fep_checkout is None:
        pytest.skip(
            "Set GNN_TEST_NATIVE_LEAN and GNN_TEST_FEP_ROOT to qualify native export"
        )
    assert lean_executable and fep_checkout, "Both native Lean inputs are required"
    lean = str(Path(lean_executable).resolve(strict=True))
    fep = Path(fep_checkout).resolve(strict=True)
    repository = Path(__file__).resolve().parents[2]
    pin = json.loads((repository / ".github/fep-lean-pair.json").read_text())[
        "revision"
    ]

    def companion_blob(path: str) -> bytes:
        return subprocess.check_output(
            ["git", "-C", str(fep), "show", f"{pin}:{path}"], timeout=15
        )

    toolchain = companion_blob("lean/lean-toolchain").decode().strip()
    version = subprocess.check_output([lean, "--version"], text=True, timeout=15)
    assert f"version {toolchain.rsplit(':v', 1)[1]}," in version

    project_module = tmp_path / "FepSketches/gnn_document.lean"
    project_module.parent.mkdir()
    project_module.write_bytes(
        companion_blob("src/fep_formal/formal/gnn_document.lean")
    )
    environment = {**os.environ, "LEAN_PATH": str(tmp_path)}
    subprocess.run(
        [lean, "-o", str(project_module.with_suffix(".olean")), str(project_module)],
        cwd=tmp_path,
        env=environment,
        check=True,
        timeout=45,
    )

    fixture = LeanSerializer().serialize(_finite_fixture())
    proof = """
example : document.sections[2]? = some (.modelName "Test Model") := rfl
example : (stateSpaceDecls document).map (fun decl => (decl.name, decl.dims)) =
    [("A", [.lit 2, .lit 2]), ("s", [.lit 2, .lit 1])] := rfl
"""
    source = tmp_path / "Fixture.lean"

    def check_native(text: str) -> subprocess.CompletedProcess[str]:
        source.write_text(text + proof, encoding="utf-8")
        return subprocess.run(
            [lean, str(source)],
            cwd=tmp_path,
            env=environment,
            text=True,
            capture_output=True,
            timeout=45,
        )

    original = check_native(fixture)
    assert original.returncode == 0, original.stdout + original.stderr

    body_mutation = fixture.replace("GnnDim.lit 1", "GnnDim.lit 3", 1)
    parsed = LeanGNNParser().parse_string(body_mutation)
    assert parsed.success, parsed.errors
    assert [variable.dimensions for variable in parsed.model.variables] == [
        [2, 2],
        [2, 1],
    ]
    body_check = check_native(body_mutation)
    assert body_check.returncode == 1
    assert "type mismatch" in (body_check.stdout + body_check.stderr).lower()

    snapshot_mutation = fixture.replace(
        '"model_name":"Test Model"', '"model_name":"Snapshot Mutation"', 1
    )
    parsed = LeanGNNParser().parse_string(snapshot_mutation)
    assert parsed.success, parsed.errors
    assert parsed.model.model_name == "Snapshot Mutation"
    snapshot_check = check_native(snapshot_mutation)
    assert snapshot_check.returncode == 0, snapshot_check.stdout + snapshot_check.stderr
