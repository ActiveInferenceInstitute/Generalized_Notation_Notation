"""Extension-section registry, naming rule and grammar production.

Sections outside the section contract are extension sections. The registry
(``gnn.schemas.extension_registry``) classifies every heading, states the
registration rules, and the grammars carry the matching production. Parsers
keep extension sections verbatim through every registered format.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import gnn.grammars
from gnn.parsers import (
    GNNFormat,
    GNNInternalRepresentation,
    GNNParsingSystem,
    MarkdownGNNParser,
    MarkdownSerializer,
    ParseError,
)
from gnn.parsers.model_semantics import semantic_digest
from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY
from gnn.schemas import extension_registry as registry
from gnn.schemas.extension_registry import ExtensionSection
from gnn.schemas.section_contract import (
    CANONICAL_GNN_SECTIONS,
    OPTIONAL_SECTIONS,
    REQUIRED_SECTIONS,
)

GRAMMARS = Path(gnn.grammars.__file__).parent

BOUNDARY_EXTENSIONS = {
    "BoundaryAnnotation": "An existing note with α and no structured fields.",
    "X-NEST-BoundaryAnnotation": "An owner-defined note.\nReference grid: cell centres.",
}

SOURCE = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Private Extension Section

## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]
A[2,2,type=float]

## Connections
s-A
A-o

## InitialParameterization
A={(0.9,0.1),(0.1,0.9)}

## X-Acme-LabBinding
step: incubate
temperature: 37

## Time
Static

## Footer
Private Extension Section

## Lab Notes
unregistered free text
"""
SOURCE += "".join(
    f"\n## {name}\n{body}\n" for name, body in BOUNDARY_EXTENSIONS.items()
)


def test_every_registered_entry_meets_the_registration_rules() -> None:
    for name, entry in registry.REGISTERED_EXTENSION_SECTIONS.items():
        assert entry.name == name
        assert registry.registration_problems(entry) == [], name
    assert registry.registered_sections() == tuple(
        sorted(registry.REGISTERED_EXTENSION_SECTIONS.values(), key=lambda e: e.name)
    )


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("ModelName", "contract"),
        ("Model Name", "contract"),
        ("ActInf Ontology Annotation", "contract"),
        ("ImageFromPaper", "contract"),
        ("X-Acme-LabBinding", "private"),
        ("  X-Acme2-Lab_Binding_2  ", "private"),
        ("X-Acme", "unregistered"),
        ("X--LabBinding", "unregistered"),
        ("x-acme-LabBinding", "unregistered"),
        ("Lab Binding", "unregistered"),
        ("LabBinding", "unregistered"),
    ],
)
def test_classify_section(heading: str, expected: str) -> None:
    assert registry.classify_section(heading) == expected


def test_contract_sections_cover_the_section_contract() -> None:
    assert set(registry.CONTRACT_SECTIONS) == {
        *CANONICAL_GNN_SECTIONS,
        *REQUIRED_SECTIONS,
        *OPTIONAL_SECTIONS,
    }
    assert len(registry.CONTRACT_SECTIONS) == len(set(registry.CONTRACT_SECTIONS))
    for name in registry.CONTRACT_SECTIONS:
        assert registry.classify_section(name) == "contract"


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        (ExtensionSection("Footer", "Acme", "notes"), "section-contract name"),
        (ExtensionSection("model name", "Acme", "notes"), "not a plain identifier"),
        (ExtensionSection("modelname", "Acme", "notes"), "section-contract name"),
        (ExtensionSection("X-Acme-Lab", "Acme", "notes"), "private X- prefix"),
        (ExtensionSection("LabBinding", " ", "notes"), "owner is empty"),
        (ExtensionSection("LabBinding", "Acme", ""), "purpose is empty"),
        (ExtensionSection("LabBinding", "Acme", "notes", " "), "schema reference"),
    ],
)
def test_registration_problems_reject_malformed_entries(
    entry: ExtensionSection, problem: str
) -> None:
    problems = registry.registration_problems(entry)
    assert any(problem in item for item in problems), problems


def test_registration_rejects_a_name_owned_by_another_entry() -> None:
    owned = ExtensionSection("LabBinding", "Acme", "lab protocol binding")
    table = {"LabBinding": owned}
    assert registry.registration_problems(owned, table) == []
    other = ExtensionSection("LabBinding", "Beta", "lab protocol binding")
    assert registry.registration_problems(other, table) == [
        "name 'LabBinding' is already registered to 'Acme'"
    ]


def test_registry_document_is_deterministic_and_complete() -> None:
    document = registry.registry_document()
    assert document == registry.registry_document()
    assert document["schema"] == "gnn-extension-sections/v1"
    assert document["registered"] == [
        entry.to_dict() for entry in registry.registered_sections()
    ]
    assert document["private_prefix"] == "X-"
    assert document["private_pattern"] == registry.PRIVATE_SECTION_PATTERN.pattern
    assert document["contract_sections"] == list(registry.CONTRACT_SECTIONS)


def test_grammars_carry_the_extension_production() -> None:
    ebnf = (GRAMMARS / "ebnf.ebnf").read_text(encoding="utf-8")
    bnf = (GRAMMARS / "bnf.bnf").read_text(encoding="utf-8")
    prefix = registry.PRIVATE_SECTION_PREFIX
    assert "gnn_file = gnn_header, {extension_section}," in ebnf
    assert "extension_section = " in ebnf
    assert f'private_extension_name = "{prefix}", extension_owner' in ebnf
    assert "<extension_sections> ::=" in bnf
    assert f'<private_extension_name> ::= "{prefix}" <extension_owner>' in bnf


@pytest.fixture(scope="module")
def parsed_model():  # type: ignore[no-untyped-def]
    parsed = MarkdownGNNParser().parse_string(SOURCE)
    assert parsed.success, parsed.errors
    return parsed.model


def test_parser_keeps_extension_sections_verbatim(parsed_model) -> None:  # type: ignore[no-untyped-def]
    assert parsed_model.extensions["X-Acme-LabBinding"] == (
        "step: incubate\ntemperature: 37"
    )
    assert parsed_model.extensions["Lab Notes"] == "unregistered free text"
    assert {
        name: parsed_model.extensions[name] for name in BOUNDARY_EXTENSIONS
    } == BOUNDARY_EXTENSIONS
    assert registry.classify_sections(parsed_model.raw_sections) == [
        {
            "name": "X-Acme-LabBinding",
            "class": "private",
            "owner": "Acme",
            "schema": None,
        },
        {"name": "Lab Notes", "class": "unregistered", "owner": None, "schema": None},
        {
            "name": "BoundaryAnnotation",
            "class": "unregistered",
            "owner": None,
            "schema": None,
        },
        {
            "name": "X-NEST-BoundaryAnnotation",
            "class": "private",
            "owner": "NEST",
            "schema": None,
        },
    ]
    markdown = SERIALIZER_REGISTRY[GNNFormat.MARKDOWN]().serialize(parsed_model)
    reopened = MarkdownGNNParser().parse_string(markdown)
    assert reopened.success and reopened.model is not None, reopened.errors
    assert reopened.model.extensions == parsed_model.extensions

    original_digest = semantic_digest(parsed_model)
    unchanged = MarkdownGNNParser().parse_string(SOURCE)
    assert unchanged.success and unchanged.model is not None, unchanged.errors
    assert semantic_digest(unchanged.model) == original_digest
    for body in BOUNDARY_EXTENSIONS.values():
        changed = MarkdownGNNParser().parse_string(
            SOURCE.replace(body, f"{body} Updated.", 1)
        )
        assert changed.success and changed.model is not None, changed.errors
        assert semantic_digest(changed.model) != original_digest


@pytest.mark.parametrize(
    "fmt",
    sorted(
        (fmt for fmt in SERIALIZER_REGISTRY if fmt is not GNNFormat.MARKDOWN),
        key=lambda fmt: fmt.value,
    ),
    ids=lambda fmt: fmt.value,
)
def test_private_section_survives_every_format(parsed_model, fmt: GNNFormat) -> None:  # type: ignore[no-untyped-def]
    system = GNNParsingSystem()
    registered = system.parse_string(system.serialize(parsed_model, fmt), fmt)
    direct = PARSER_REGISTRY[fmt]().parse_string(
        SERIALIZER_REGISTRY[fmt]().serialize(parsed_model)
    )
    for result in (registered, direct):
        assert result.success and result.model is not None, result.errors
        assert result.model.extensions == parsed_model.extensions
        markdown = system.serialize(result.model, GNNFormat.MARKDOWN)
        assert "## X-Acme-LabBinding\nstep: incubate\ntemperature: 37" in markdown
        for name, body in BOUNDARY_EXTENSIONS.items():
            assert f"## {name}\n{body}" in markdown


@pytest.mark.parametrize("empty_name", BOUNDARY_EXTENSIONS)
@pytest.mark.parametrize("fmt", SERIALIZER_REGISTRY, ids=lambda fmt: fmt.value)
def test_empty_extension_keeps_its_identity(empty_name: str, fmt: GNNFormat) -> None:
    """Distinguish an explicitly empty section from an absent one on re-export."""
    source = (
        "## GNNVersionAndFlags\nGNN v1\n\n## ModelName\nMixed boundaries\n\n"
        "## ModelAnnotation\nOne empty heading.\n"
    )
    bodies = {**BOUNDARY_EXTENSIONS, empty_name: ""}
    present = MarkdownGNNParser().parse_string(
        source + "".join(f"\n## {key}\n{body}\n" for key, body in bodies.items())
    )
    absent = MarkdownGNNParser().parse_string(
        source
        + "".join(f"\n## {key}\n{body}\n" for key, body in bodies.items() if body)
    )
    assert present.success and present.model is not None
    assert absent.success and absent.model is not None
    assert present.model.extensions == bodies
    assert empty_name not in absent.model.extensions
    expected = semantic_digest(present.model)
    assert expected != semantic_digest(absent.model)

    system = GNNParsingSystem()
    direct = PARSER_REGISTRY[fmt]().parse_string(
        SERIALIZER_REGISTRY[fmt]().serialize(present.model)
    )
    registered = system.parse_string(system.serialize(present.model, fmt), fmt)
    for result in (direct, registered):
        assert result.success and result.model is not None, result.errors
        assert result.model.extensions == bodies
        markdown = system.serialize(result.model, GNNFormat.MARKDOWN)
        reopened = MarkdownGNNParser().parse_string(markdown)
        assert reopened.success and reopened.model is not None, reopened.errors
        assert reopened.model.extensions == bodies
        assert semantic_digest(reopened.model) == expected


@pytest.mark.parametrize("name", BOUNDARY_EXTENSIONS)
@pytest.mark.parametrize(
    "body",
    [
        "prior: 0.5\n  ## ModelName\nReplacement",
        "prior: 0.5\n---\nposterior: 0.75",
        "prior: 0.5\n  ----  \nposterior: 0.75",
        "  prior: 0.5",
        "prior: 0.5\n",
        "prior: 0.5\rposterior: 0.75",
        {"prior": 0.5, "posterior": 0.75},
    ],
)
def test_refuse_lossy_markdown_extension(
    tmp_path: Path, name: str, body: object
) -> None:
    """A structured source must never replace, split or silently trim an extension."""
    system = GNNParsingSystem()
    model = GNNInternalRepresentation(model_name="Sensor", extensions={name: body})
    source = tmp_path / "source.json"
    target = tmp_path / "target.md"
    system.serialize_to_file(model, source)
    restored = system.parse_file(source)
    assert restored.success and restored.model.extensions == model.extensions
    original = semantic_digest(restored.model)

    with pytest.raises(ValueError, match=name):
        MarkdownSerializer().serialize(restored.model)
    with pytest.raises(ParseError, match=name):
        system.serialize(restored.model, GNNFormat.MARKDOWN)
    assert semantic_digest(restored.model) == original

    target.write_text("existing model", encoding="utf-8")
    with pytest.raises(ParseError, match=name):
        system.convert_file(source, target)
    assert target.read_text(encoding="utf-8") == "existing model"


@pytest.mark.parametrize(
    "name",
    ["", " Model", "X-NEST-Notes ", "Model Name", "A\n## B", "A\rB"],
)
def test_refuse_ambiguous_extension_heading(name: str) -> None:
    model = GNNInternalRepresentation(model_name="Sensor", extensions={name: "body"})
    with pytest.raises(ValueError, match="extension"):
        MarkdownSerializer().serialize(model)


@pytest.mark.parametrize("fmt", SERIALIZER_REGISTRY, ids=lambda fmt: fmt.value)
def test_transport_boundary_text_and_structured_values(fmt: GNNFormat) -> None:
    """Keep ordinary Markdown text literal and transport richer records elsewhere."""
    bodies: dict[str, object] = {
        "BoundaryAnnotation": "ΔF = 0\n\\## literal heading\nτ --- β",
        "X-NEST-BoundaryAnnotation": "q(s) = (0.25, 0.75)\n### Note\n  scale = 1",
    }
    if fmt is not GNNFormat.MARKDOWN:
        bodies["BoundaryAnnotation"] = "before\n## ModelName\nother\n---\nafter"
        bodies["X-NEST-BoundaryAnnotation"] = {"scale": 1, "q": [0.25, 0.75]}
    model = GNNInternalRepresentation(model_name="Sensor", extensions=bodies)
    system = GNNParsingSystem()
    direct = PARSER_REGISTRY[fmt]().parse_string(
        SERIALIZER_REGISTRY[fmt]().serialize(model)
    )
    registered = system.parse_string(system.serialize(model, fmt), fmt)
    for result in (direct, registered):
        assert result.success and result.model is not None, result.errors
        assert result.model.model_name == "Sensor"
        assert result.model.extensions == bodies
        if fmt is not GNNFormat.MARKDOWN:
            with pytest.raises(ValueError, match="BoundaryAnnotation"):
                MarkdownSerializer().serialize(result.model)
