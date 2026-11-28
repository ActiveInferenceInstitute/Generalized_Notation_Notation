"""Embedded model data restores authored semantics through registered formats."""

import ast
import json
from pathlib import Path

import pytest

from gnn.parsers.common import (
    Connection,
    Equation,
    GNNFormat,
    GNNInternalRepresentation,
    Parameter,
    TimeSpecification,
    Variable,
)
from gnn.parsers.system import GNNParsingSystem


def test_python_file_round_trip_preserves_embedded_semantics(tmp_path: Path) -> None:
    system = GNNParsingSystem()
    model = GNNInternalRepresentation(
        model_name="Weighted",
        version="2.1",
        checksum="measured-content",
        variables=[
            Variable(
                name="s",
                dimensions=[2],
                description="latent state",
                constraints={"dimension_references": ["n_states"]},
            )
        ],
        connections=[
            Connection(
                source_variables=["s"],
                target_variables=["s"],
                weight=0.75,
                annotation="recurrence",
                description="recursive transition",
            )
        ],
        parameters=[
            Parameter(
                name="scale",
                value=0.25,
                type_hint="float",
                section="ModelParameters",
                description="gain",
                metadata={"unit": "ratio"},
            )
        ],
        equations=[
            Equation(
                label="Update",
                content="s = 0.75 s",
                format="ascii",
                description="one update",
            )
        ],
        time_specification=TimeSpecification(
            time_type="Dynamic", metadata={"time_variable": "step"}
        ),
        extensions={"footer": "generated model"},
    )

    path = tmp_path / "model.py"
    system.serialize_to_file(model, path, GNNFormat.PYTHON)
    result = system.parse_file(path)

    assert result.success, result.errors
    restored = result.model
    assert restored.version == "2.1"
    assert restored.checksum == "measured-content"
    assert restored.variables[0].description == "latent state"
    assert restored.variables[0].constraints == {"dimension_references": ["n_states"]}
    assert restored.connections[0].weight == pytest.approx(0.75)
    assert restored.connections[0].annotation == "recurrence"
    assert restored.connections[0].description == "recursive transition"
    assert restored.parameters[0].type_hint == "float"
    assert restored.parameters[0].section == "ModelParameters"
    assert restored.parameters[0].description == "gain"
    assert restored.parameters[0].metadata == {"unit": "ratio"}
    assert len(restored.equations) == 1
    equation = restored.equations[0]
    assert (
        equation.label,
        equation.content,
        equation.format,
        equation.description,
    ) == (
        "Update",
        "s = 0.75 s",
        "ascii",
        "one update",
    )
    assert restored.time_specification is not None
    assert restored.time_specification.metadata == {"time_variable": "step"}
    assert restored.extensions == {"footer": "generated model"}


@pytest.mark.parametrize(
    ("format_name", "comment", "default_hint"),
    [
        (GNNFormat.LEAN, "--", "constant"),
        (GNNFormat.BNF, "#", None),
    ],
)
def test_embedded_readers_keep_legacy_equation_text_and_type_defaults(
    format_name: GNNFormat, comment: str, default_hint: str | None
) -> None:
    legacy_payload = {
        "model_name": "Legacy",
        "parameters": [
            {"name": "explicit", "value": 1, "param_type": "integer"},
            {"name": "implicit", "value": 2},
        ],
        "equations": ["s = 0.75 s"],
    }
    result = GNNParsingSystem().parse_string(
        f"{comment} MODEL_DATA: {json.dumps(legacy_payload)}\n", format_name
    )

    assert result.success, result.errors
    assert result.model.version == "1.0"
    assert [parameter.type_hint for parameter in result.model.parameters] == [
        "integer",
        default_hint,
    ]
    assert [equation.content for equation in result.model.equations] == ["s = 0.75 s"]


@pytest.mark.parametrize("name", ["Model v2.1", "2.1 Model", "Simple-Model"])
def test_python_export_quotes_authored_strings(name: str) -> None:
    annotation = 'A model with a literal """ and an escaped \n sequence.'
    description = 'State with "quoted" notation.'
    variable_name = 'sensor["temperature"]'
    system = GNNParsingSystem()
    model = GNNInternalRepresentation(
        name,
        annotation=annotation,
        variables=[Variable(name=variable_name, description=description)],
        parameters=[Parameter(name='offset["site"]', value={"text": "a\nb"})],
    )

    content = system.serialize(model, GNNFormat.PYTHON)
    source = ast.parse(content)
    module_docstring = ast.get_docstring(source, clean=False)
    assert module_docstring is not None and annotation in module_docstring
    model_class = next(node for node in source.body if isinstance(node, ast.ClassDef))
    assert model_class.name.isidentifier()
    assert ast.get_docstring(model_class) == f"GNN Model: {name}"
    if name == "Simple-Model":
        assert model_class.name == "SimpleModelModel"
    strings = {
        node.value
        for node in ast.walk(model_class)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert {variable_name, description, 'offset["site"]', "a\nb"} <= strings
    parsed = system.parse_string(content, GNNFormat.PYTHON)
    assert parsed.success, parsed.errors
    assert parsed.model.model_name == name
    assert parsed.model.annotation == annotation
