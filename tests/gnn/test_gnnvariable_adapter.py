"""The schema-level GNNVariable converts to the canonical gnn.types one (core-043)."""

from __future__ import annotations

from gnn.schema.parser import parse_state_space
from gnn.schema.types import GNNVariable as SchemaVariable
from gnn.types import GNNVariable as CanonicalVariable
from gnn.types.definitions import GNNVariable as DefinitionVariable


def test_gnn_types_exports_the_definitions_class() -> None:
    assert CanonicalVariable is DefinitionVariable


def test_to_definition_maps_every_field() -> None:
    schema = SchemaVariable(
        name="A", dimensions=["3", "num_states"], dtype="int", default="0", line=7
    )
    canonical = schema.to_definition()
    assert isinstance(canonical, DefinitionVariable)
    assert canonical.name == "A"
    assert canonical.dimensions == [3, "num_states"]
    assert canonical.data_type == "int"
    assert canonical.line_number == 7
    assert canonical.format_specific_metadata == {"default": "0"}


def test_parsed_declarations_convert() -> None:
    content = "## StateSpaceBlock\ns[3,1,type=float]\nu[num_actions,type=int]\n"
    variables, errors = parse_state_space(content)
    assert errors == []
    converted = [v.to_definition() for v in variables]
    assert [(v.name, v.dimensions, v.data_type) for v in converted] == [
        ("s", [3, 1], "float"),
        ("u", ["num_actions"], "int"),
    ]
