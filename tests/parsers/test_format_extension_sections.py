"""Every registered format keeps the sections the structured fields do not carry.

GNNSection, GNNVersionAndFlags flags, Footer, Signature and custom sections
live in ``GNNInternalRepresentation.extensions``. Twelve serializers used to
embed a hand-built MODEL_DATA copy without ``extensions``, and five format
readers ignored the key, so those sections vanished on a round trip through
seventeen formats.
"""

from __future__ import annotations

import pytest

from gnn.parsers import GNNFormat, GNNParsingSystem, MarkdownGNNParser
from gnn.parsers.system import SERIALIZER_REGISTRY

SOURCE = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Extension Sections

## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]
A[2,2,type=float]

## Connections
s-A
A-o

## InitialParameterization
A={(0.9,0.1),(0.1,0.9)}

## Lab Binding
step: incubate
temperature: 37

## Time
Static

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
