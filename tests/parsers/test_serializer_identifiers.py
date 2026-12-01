"""GNN names become valid target-language identifiers and read back unchanged.

GNN names such as ``π``, ``s'`` or ``in`` were written verbatim into TLA+,
Scala, Haskell, Agda, Maxima and other targets, where they are not
identifiers (TLA+ is ASCII-only) or are reserved words. Serializers now emit
mangled identifiers and record each changed spelling in ``MODEL_DATA``'s
``identifier_map``; readers restore the GNN names.

The identifier syntax and keywords below are written out independently of
``gnn.parsers.identifiers`` from each language's reference.
"""

from __future__ import annotations

import json
import random
import re
from typing import Callable

import pytest

from gnn.parsers.common import (
    Connection,
    DataType,
    GNNFormat,
    GNNInternalRepresentation,
    OntologyMapping,
    Parameter,
    Variable,
)
from gnn.parsers.identifiers import (
    IDENTIFIER_MAP_KEY,
    IDENTIFIER_RULES,
    identifier_map,
)
from gnn.parsers.scala_serializer import ScalaSerializer
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

NAMES = ["π", "s'", "s_prime", "in", "type", "data", "sig", "end", "Int", "TypeOK"]
NAMES += ["o", "A"]


def _model() -> GNNInternalRepresentation:
    return GNNInternalRepresentation(
        model_name="Identifier π Model-2",
        variables=[
            Variable(name=name, dimensions=[2], data_type=DataType.FLOAT)
            for name in NAMES
        ],
        connections=[
            Connection(source_variables=["s'"], target_variables=["π"]),
            Connection(source_variables=["in"], target_variables=["type", "o"]),
            Connection(source_variables=["data"], target_variables=["Int"]),
        ],
        parameters=[
            Parameter(name="π", value=[0.5, 0.5]),
            Parameter(name="in", value=1),
        ],
        ontology_mappings=[OntologyMapping(variable_name="π", ontology_term="Policy")],
    )


def _lines(pattern: str) -> Callable[[str], list[str]]:
    return lambda text: re.findall(pattern, text, re.MULTILINE)


def _tla_variables(text: str) -> list[str]:
    match = re.search(r"^VARIABLES\n  (.+)$", text, re.MULTILINE)
    assert match is not None
    return match.group(1).split(", ")


def _z_variables(text: str) -> list[str]:
    first_schema = text.split("└", 1)[0]
    return re.findall(r"^│ (\S+): ", first_schema, re.MULTILINE)


ASCII = r"[A-Za-z][A-Za-z0-9_]*"
UNICODE_PRIME = r"[^\W\d_][\w']*"

#: format -> (declared variable identifiers, identifier syntax, keywords)
NATIVE: dict[GNNFormat, tuple[Callable[[str], list[str]], str, set[str]]] = {
    GNNFormat.TLA_PLUS: (_tla_variables, ASCII, {"IN", "Int", "Real", "TypeOK"}),
    GNNFormat.COQ: (
        _lines(r"^Parameter (\S+) :"),
        r"[^\W\d][\w']*",
        {"end", "in", "fun", "match", "Type", "forall", "R"},
    ),
    GNNFormat.ALLOY: (
        _lines(r"^one sig (\S+) \{"),
        ASCII,
        {"in", "sig", "Int", "some", "all", "one", "set", "module"},
    ),
    GNNFormat.Z_NOTATION: (_z_variables, ASCII, {"if", "then", "else", "let"}),
    GNNFormat.SCALA: (
        _lines(r"^  type (\S+) ="),
        r"[^\W\d]\w*",
        {"type", "val", "object", "class", "def", "match"},
    ),
    GNNFormat.HASKELL: (
        _lines(r"^data (\S+) = \1 "),
        r"[^\W\d_a-z][\w']*",
        {"Int", "Double", "Bool", "String"},
    ),
    GNNFormat.AGDA: (
        _lines(r"^postulate (\S+) :"),
        UNICODE_PRIME,
        {"data", "in", "module", "where", "postulate", "Set"},
    ),
    GNNFormat.ISABELLE: (
        _lines(r"^type_synonym (\S+) ="),
        r"[A-Za-z][A-Za-z0-9_']*",
        {"end", "in", "and", "begin", "where", "real"},
    ),
    GNNFormat.MAXIMA: (
        _lines(r"^([^/\s:]+): matrix"),
        ASCII,
        {"in", "and", "or", "do", "then", "else", "for"},
    ),
    GNNFormat.XSD: (
        _lines(r'<xs:element name="([^"]+)" type='),
        r"(?![Xx][Mm][Ll])[^\W\d][\w.\-]*",
        set(),
    ),
}

#: format -> (top-level name pattern, identifier syntax)
MODULES: dict[GNNFormat, tuple[str, str]] = {
    GNNFormat.TLA_PLUS: (r"^---- MODULE (\S+) ----", ASCII),
    GNNFormat.COQ: (r"^Module (\S+)\.", r"[^\W\d][\w']*"),
    GNNFormat.ALLOY: (r"^module (\S+)", ASCII),
    GNNFormat.Z_NOTATION: (r"^┌─ (\S+) ─┐", ASCII),
    GNNFormat.SCALA: (r"^object (\S+) \{", r"[^\W\d]\w*"),
    GNNFormat.HASKELL: (r"^module (\S+) where", r"[^\W\d_a-z][\w']*"),
    GNNFormat.AGDA: (r"^module (\S+) where", UNICODE_PRIME),
    GNNFormat.ISABELLE: (r"^theory (\S+)", r"[A-Za-z][A-Za-z0-9_']*"),
    GNNFormat.PROTOBUF: (r"^package (\S+);", r"[a-z_][a-z0-9_]*"),
}


def _payload(text: str) -> dict:
    start = text.index("{", text.index("MODEL_DATA:"))
    payload, _ = json.JSONDecoder().raw_decode(text, start)
    return payload


@pytest.mark.parametrize(
    "fmt",
    sorted(SERIALIZER_REGISTRY, key=lambda fmt: fmt.value),
    ids=lambda fmt: fmt.value,
)
def test_round_trip_restores_gnn_names(fmt: GNNFormat) -> None:
    model = _model()
    text = SERIALIZER_REGISTRY[fmt]().serialize(model)
    restored = PARSER_REGISTRY[fmt]().parse_string(text)
    assert restored.success, restored.errors
    restored_model = restored.model

    assert sorted(v.name for v in restored_model.variables) == sorted(NAMES)
    # XML and YAML write connections in sorted order.
    assert sorted(
        (c.source_variables, c.target_variables) for c in restored_model.connections
    ) == sorted((c.source_variables, c.target_variables) for c in model.connections)
    assert sorted(p.name for p in restored_model.parameters) == ["in", "π"]


@pytest.mark.parametrize(
    "fmt", sorted(NATIVE, key=lambda fmt: fmt.value), ids=lambda fmt: fmt.value
)
def test_declared_identifiers_are_valid_and_map_back(fmt: GNNFormat) -> None:
    extract, syntax, keywords = NATIVE[fmt]
    text = SERIALIZER_REGISTRY[fmt]().serialize(_model())
    declared = extract(text)

    assert len(declared) == len(set(declared)) == len(NAMES)
    for identifier in declared:
        assert re.fullmatch(syntax, identifier), identifier
        assert identifier not in keywords, identifier

    renamed = _payload(text).get(IDENTIFIER_MAP_KEY, {})
    assert set(renamed) <= set(declared)
    assert sorted(renamed.get(name, name) for name in declared) == sorted(NAMES)


@pytest.mark.parametrize(
    "fmt", sorted(MODULES, key=lambda fmt: fmt.value), ids=lambda fmt: fmt.value
)
def test_top_level_names_are_identifiers(fmt: GNNFormat) -> None:
    pattern, syntax = MODULES[fmt]
    text = SERIALIZER_REGISTRY[fmt]().serialize(_model())
    match = re.search(pattern, text, re.MULTILINE)
    assert match is not None
    assert re.fullmatch(syntax, match.group(1)), match.group(1)


def test_collisions_resolve_deterministically() -> None:
    rule = IDENTIFIER_RULES["tla_plus"]
    names = ["π", "pi", "pi_2", "s'", "s_prime", "IN", "TypeOK"]
    expected = {
        "IN": "IN_",
        "TypeOK": "TypeOK_",
        "pi": "pi",
        "pi_2": "pi_2",
        "s'": "s_prime_2",
        "s_prime": "s_prime",
        "π": "pi_3",
    }
    assert identifier_map(names, rule) == expected
    shuffled = names[:]
    random.Random(7).shuffle(shuffled)
    assert identifier_map(shuffled, rule) == expected
    assert identifier_map(names, rule, taken=["pi"])["pi"] == "pi_3"


def test_haskell_types_start_uppercase() -> None:
    emitted = identifier_map(["s", "S", "π", "data"], IDENTIFIER_RULES["haskell"])
    assert emitted == {"S": "S", "data": "Data", "s": "S_2", "π": "Π"}


def test_caseless_and_xml_names_get_a_prefix() -> None:
    assert identifier_map(["中"], IDENTIFIER_RULES["haskell"]) == {"中": "V中"}
    assert identifier_map(["中"], IDENTIFIER_RULES["tla_plus"]) == {"中": "u4e2d"}
    assert identifier_map(["XMLx"], IDENTIFIER_RULES["xsd"]) == {"XMLx": "vXMLx"}


def test_readers_apply_the_identifier_map() -> None:
    """A payload that uses emitted spellings reads back under GNN names."""
    text = ScalaSerializer().serialize(_model())
    payload = _payload(text)
    renamed = payload[IDENTIFIER_MAP_KEY]
    emitted = {name: identifier for identifier, name in renamed.items()}
    for variable in payload["variables"]:
        variable["name"] = emitted.get(variable["name"], variable["name"])
    for connection in payload["connections"]:
        for key in ("source_variables", "target_variables"):
            connection[key] = [emitted.get(name, name) for name in connection[key]]

    edited = "// MODEL_DATA: " + json.dumps(payload) + "\n"
    restored = PARSER_REGISTRY[GNNFormat.SCALA]().parse_string(edited)
    assert restored.success, restored.errors
    assert sorted(v.name for v in restored.model.variables) == sorted(NAMES)
    assert restored.model.connections[0].source_variables == ["s'"]
