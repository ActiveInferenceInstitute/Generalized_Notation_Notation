"""Section-heading spelling: canonical, spaced and unrecognized headings.

``MarkdownGNNParser`` keys its section parsers by canonical heading name. A
heading that differs from one of those names only by whitespace must reach the
same parser and say so through ``ParseResult.warnings``; an ontology-looking
heading that names nothing must not leave silently empty ontology bindings.
"""

from __future__ import annotations

import logging

import pytest

from gnn.parsers import GNNParsingSystem
from gnn.parsers.common import GNNFormat
from gnn.parsers.markdown_parser import MarkdownGNNParser

pytestmark = [pytest.mark.unit, pytest.mark.fast]

BODY = (
    "## GNNSection\nHeadingProbe\n"
    "## GNNVersionAndFlags\nGNN v1\n"
    "## ModelName\nHeading probe\n"
    "## StateSpaceBlock\ns[2,1,type=int]\n"
    "## Connections\ns>s\n"
    "## Time\nStatic\n"
)


def _annotated(heading: str) -> str:
    return BODY + f"{heading}\ns=HiddenState\n"


def _warning_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


def test_canonical_ontology_heading_parses_without_heading_warning() -> None:
    result = MarkdownGNNParser().parse_string(_annotated("## ActInfOntologyAnnotation"))

    assert [m.ontology_term for m in result.model.ontology_mappings] == ["HiddenState"]
    assert not [w for w in result.warnings if "heading" in w]


def test_spaced_ontology_heading_is_normalized_with_visible_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gnn.parsers.markdown_parser"):
        result = MarkdownGNNParser().parse_string(
            _annotated("## ActInf Ontology Annotation")
        )

    assert [m.ontology_term for m in result.model.ontology_mappings] == ["HiddenState"]
    assert result.model.ontology_mappings[0].variable_name == "s"
    warning = next(w for w in result.warnings if "heading" in w)
    assert "'ActInf Ontology Annotation'" in warning
    assert "'ActInfOntologyAnnotation'" in warning
    assert "normalized" in warning
    assert any(
        "ActInf Ontology Annotation" in message for message in _warning_records(caplog)
    )


def test_spaced_heading_keeps_the_raw_heading_in_raw_sections() -> None:
    result = MarkdownGNNParser().parse_string(
        _annotated("## ActInf Ontology Annotation")
    )

    assert "ActInf Ontology Annotation" in result.model.raw_sections


def test_unknown_actinf_heading_warns_and_produces_no_bindings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gnn.parsers.markdown_parser"):
        result = MarkdownGNNParser().parse_string(
            _annotated("## ActInf Ontology Annotations")
        )

    assert result.model.ontology_mappings == []
    warning = next(w for w in result.warnings if "heading" in w)
    assert "'ActInf Ontology Annotations'" in warning
    assert "produced no ontology bindings" in warning
    assert any(
        "ActInf Ontology Annotations" in message for message in _warning_records(caplog)
    )


def test_registry_path_normalizes_the_spaced_heading() -> None:
    result = GNNParsingSystem().parse_string(
        _annotated("## ActInf Ontology Annotation"), GNNFormat.MARKDOWN
    )

    assert result.success, result.errors
    assert [m.ontology_term for m in result.model.ontology_mappings] == ["HiddenState"]
    assert any("normalized" in w for w in result.warnings)


def test_spaced_section_heading_normalizes_generically() -> None:
    content = (
        "## GNNSection\nHeadingProbe\n"
        "## GNNVersionAndFlags\nGNN v1\n"
        "## Model Name\nHeading probe\n"
        "## StateSpaceBlock\ns[2,1,type=int]\n"
    )

    result = MarkdownGNNParser().parse_string(content)

    assert result.model.model_name == "Heading probe"
    assert any("'Model Name'" in w and "'ModelName'" in w for w in result.warnings)


@pytest.mark.parametrize("slashes", range(4))
@pytest.mark.parametrize("heading", ["## ModelName", "## Notes", "### Details", "##"])
def test_annotation_headings_escape_exactly_once(slashes: int, heading: str) -> None:
    from gnn.parsers.markdown_serializer import MarkdownSerializer
    from gnn.schema_validator.syntax import GNNParser

    parser = MarkdownGNNParser()
    model = parser.parse_string(BODY).model
    line = "\\" * slashes + heading
    model.annotation = f"{line}\n  {line}\nordinary \\path ## inline\nlast"
    document = MarkdownSerializer().serialize(model)
    assert f"## ModelAnnotation\n\\{line}\n  \\{line}\n" in document
    result = parser.parse_string(document)
    assert result.success, result.errors
    assert result.model.annotation == model.annotation
    assert result.model.raw_sections["ModelAnnotation"].startswith("\\" + line)
    assert result.model.model_name == "Heading probe"
    assert [v.name for v in result.model.variables] == ["s"]
    assert "Notes" not in result.model.raw_sections
    assert MarkdownSerializer().serialize(result.model) == document
    formal = GNNParser(enhanced_validation=False).parse_content(document)
    assert formal.model_annotation == model.annotation
    assert formal.model_name == "Heading probe"


def test_true_heading_after_escaped_annotation_keeps_its_own_section() -> None:
    source = "## ModelAnnotation\n\\## ModelName\n\\# ordinary\n## ModelName\nReal\n## Notes\n\\## stays"
    result = MarkdownGNNParser().parse_string(source)
    assert result.success, result.errors
    assert result.model.annotation == "## ModelName\n\\# ordinary"
    assert result.model.model_name == "Real"
    assert result.model.raw_sections["Notes"] == "\\## stays"


def test_visualization_annotation_text_is_never_executable_structure() -> None:
    from gnn.visualization.parse.markdown import parse_gnn_content

    raw = "\\## StateSpaceBlock\nY[2,type=float]\n\\## Connections\nY>X\nY=[1,2]\n\\\\## Notes"
    parsed = parse_gnn_content(
        "## ModelAnnotation\n" + raw + "\n## StateSpaceBlock\nX[1,type=float]"
    )
    assert parsed["raw_sections"]["ModelAnnotation"] == raw
    assert parsed["sections"]["ModelAnnotation"] == [
        "## StateSpaceBlock",
        "Y[2,type=float]",
        "## Connections",
        "Y>X",
        "Y=[1,2]",
        "\\## Notes",
    ]
    assert [v["name"] for v in parsed["variables"]] == ["X"]
    assert parsed["connections"] == parsed["parameters"] == parsed["matrices"] == []
