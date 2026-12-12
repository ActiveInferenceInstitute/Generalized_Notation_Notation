"""Every registered format keeps the sections the structured fields do not carry.

GNNSection, GNNVersionAndFlags flags, Footer, Signature and custom sections
live in ``GNNInternalRepresentation.extensions``. Twelve serializers used to
embed a hand-built MODEL_DATA copy without ``extensions``, and five format
readers ignored the key, so those sections vanished on a round trip through
seventeen formats.
"""

from __future__ import annotations

import json

import pytest

from gnn.parsers import GNNFormat, GNNParsingSystem, MarkdownGNNParser
from gnn.parsers.common import GNNInternalRepresentation, Parameter
from gnn.parsers.system import SERIALIZER_REGISTRY

SOURCE = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1.1

## ModelName
Extension Sections

## StateSpaceBlock
s[2,1,type=float] # hidden state
o[2,1,type=int]
A[2,2,type=float]

## Connections
s-A # input
A-o

## InitialParameterization
A={(0.9,0.1),(0.1,0.9)} # sensor
t=2 # count

## Equations
E = t + 1

## Lab Binding
step: incubate
temperature: 37

## Time
Dynamic
DiscreteTime=t
StepSize=dt

## ModelParameters
learning_rate=0.5 # gain

## Footer
Extension Sections

## Signature
Reviewed
"""

FORMATS = sorted(
    (fmt for fmt in SERIALIZER_REGISTRY if fmt is not GNNFormat.MARKDOWN),
    key=lambda fmt: fmt.value,
)


@pytest.fixture(scope="module")
def source_model():  # type: ignore[no-untyped-def]
    parsed = MarkdownGNNParser().parse_string(SOURCE)
    assert parsed.success, parsed.errors
    assert {"gnn_section", "footer", "signature", "Lab Binding"} <= set(
        parsed.model.extensions
    )
    return parsed.model


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda fmt: fmt.value)
def test_round_trip_keeps_extension_sections(source_model, fmt: GNNFormat) -> None:  # type: ignore[no-untyped-def]
    system = GNNParsingSystem()
    text = system.serialize(source_model, fmt)
    assert isinstance(text, str)
    result = system.parse_string(text, fmt)
    assert result.success, result.errors
    assert result.model.extensions == source_model.extensions

    markdown = system.serialize(result.model, GNNFormat.MARKDOWN)
    assert "## GNNSection\nActInfPOMDP" in markdown
    assert "## Lab Binding\nstep: incubate\ntemperature: 37" in markdown
    assert "## Footer\nExtension Sections" in markdown
    assert "## Signature\nReviewed" in markdown


@pytest.mark.parametrize(
    "fmt", sorted(SERIALIZER_REGISTRY, key=lambda f: f.value), ids=lambda fmt: fmt.value
)
def test_parameter_sections_round_trip(
    source_model: GNNInternalRepresentation, fmt: GNNFormat
) -> None:
    """A scalar can belong to either section. A model option stays an option."""
    system = GNNParsingSystem()
    text = system.serialize(source_model, fmt)
    result = system.parse_string(text, fmt)
    assert result.success, result.errors
    restored = result.model
    assert restored.version == "1.1"
    assert restored.time_specification is not None
    assert restored.time_specification.metadata == {
        "time_variable": "t",
        "source_declarations": ["StepSize=dt"],
    }
    assert {v.name: v.description for v in restored.variables}["s"] == "hidden state"
    assert any(c.description == "input" for c in restored.connections)
    assert [eq.content for eq in restored.equations] == ["E = t + 1"]
    assert len(restored.parameters) == 3
    assert {
        p.name: (p.section, p.value, p.description) for p in restored.parameters
    } == {
        "A": ("InitialParameterization", [[0.9, 0.1], [0.1, 0.9]], "sensor"),
        "t": ("InitialParameterization", 2, "count"),
        "learning_rate": ("ModelParameters", 0.5, "gain"),
    }
    markdown = system.serialize(restored, GNNFormat.MARKDOWN)
    assert "## Time\nDynamic\nDiscreteTime=t\nStepSize=dt\n" in markdown
    assert "## ModelParameters\nlearning_rate: 0.5 # gain\n" in markdown
    assert "A={(0.9,0.1),(0.1,0.9)} # sensor" in markdown
    if fmt is not GNNFormat.PICKLE:
        # Binary pickle memoizes object identity in addition to values.
        assert system.serialize(restored, fmt) == text


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda fmt: fmt.value)
def test_legacy_parameter_without_section(fmt: GNNFormat) -> None:
    """Interchange records predating the section key stay unassigned."""
    model = GNNInternalRepresentation(model_name="Legacy")
    model.parameters.append(Parameter(name="gain", value=0.5))
    system = GNNParsingSystem()
    result = system.parse_string(system.serialize(model, fmt), fmt)
    assert result.success, result.errors
    assert [(p.name, p.value, p.section) for p in result.model.parameters] == [
        ("gain", 0.5, None)
    ]


def test_lean_comments_extend_parser_data_only() -> None:
    """Changing section metadata preserves the document and legacy typed keys."""
    system = GNNParsingSystem()
    model = GNNInternalRepresentation(model_name="Gain")
    gain = Parameter(name="gain", value=0.5, type_hint="float")
    model.parameters.append(gain)
    original = system.serialize(model, GNNFormat.LEAN)
    gain.section = "ModelParameters"
    gain.description = "gain -- per update"
    enriched = system.serialize(model, GNNFormat.LEAN)
    before, payload = original.split("-- MODEL_DATA: ")
    after, updated = enriched.split("-- MODEL_DATA: ")
    assert before == after
    old, new = json.loads(payload), json.loads(updated)
    for key in (
        "schema_version",
        "model_family",
        "state_spaces",
        "parameterizations",
        "ontology_bindings",
    ):
        assert old[key] == new[key]
    assert new["parameters"][0]["param_type"] == "float"
    assert new["parameters"][0]["description"] == gain.description
    assert new["parameters"][0]["section"] == gain.section
