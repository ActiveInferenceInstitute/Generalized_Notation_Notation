"""One section contract, two levels, surfaced by ``gnn validate`` and the LSPs.

``gnn.schemas.section_contract`` defines the parse level (``GNN-E001``, five
sections) and the compliance level (nine sections, the formal schemas). The
parse level still sets the ``gnn validate`` exit code; the compliance level is
reported next to it (JSON ``compliance`` and a text line) and as ``GNN-W004``
diagnostics in both language servers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import gnn.cli.lsp as cli_lsp
from gnn.cli import main as cli_main
from gnn.operations.commands import run_validation_checks
from gnn.schema import (
    REQUIRED_SECTIONS as SCHEMA_REQUIRED,
)
from gnn.schema import (
    validate_compliance_sections,
    validate_required_sections,
)
from gnn.schemas.section_contract import (
    COMPLIANCE_REQUIRED_SECTIONS,
    PARSE_REQUIRED_SECTIONS,
    REQUIRED_SECTIONS,
    SectionLevel,
    check_section_compliance,
    missing_required_sections,
    required_sections,
)

#: Parse-level complete, but without ModelAnnotation, Time and Footer.
PARSE_ONLY = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Parse Level Only

## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]

## Connections
s>o

## InitialParameterization
s={(0.5, 0.5)}

## Pheromones
trail=fresh
trail=stale
"""

COMPLIANT = (
    PARSE_ONLY.replace(
        "## StateSpaceBlock",
        "## ModelAnnotation\nA compliant model.\n\n## StateSpaceBlock",
    )
    + "\n## Time\nStatic\n\n## Footer\nParse Level Only\n"
)


def test_parse_level_is_a_subset_of_the_compliance_level() -> None:
    assert set(PARSE_REQUIRED_SECTIONS) < set(COMPLIANCE_REQUIRED_SECTIONS)
    assert COMPLIANCE_REQUIRED_SECTIONS == REQUIRED_SECTIONS
    assert required_sections(SectionLevel.PARSE) == PARSE_REQUIRED_SECTIONS
    assert required_sections("compliance") == COMPLIANCE_REQUIRED_SECTIONS
    assert SCHEMA_REQUIRED == set(PARSE_REQUIRED_SECTIONS)


def test_missing_sections_follow_contract_order() -> None:
    assert missing_required_sections(PARSE_ONLY, SectionLevel.PARSE) == []
    assert missing_required_sections(PARSE_ONLY, "compliance") == [
        "ModelAnnotation",
        "Time",
        "Footer",
    ]
    compliance = check_section_compliance(PARSE_ONLY)
    assert not compliance.compliant
    assert compliance.parse_level_missing == ()
    assert compliance.to_dict() == {
        "level": "compliance",
        "compliant": False,
        "missing_sections": ["ModelAnnotation", "Time", "Footer"],
    }
    assert check_section_compliance(COMPLIANT).compliant


def test_compliance_warnings_cover_only_sections_beyond_the_parse_level() -> None:
    only_name = "## ModelName\nOrphan\n"
    errors = [e.code for e in validate_required_sections(only_name)]
    warnings = validate_compliance_sections(only_name, file_path="m.md")
    assert errors == ["GNN-E001"] * 4
    assert [w.message for w in warnings] == [
        "Missing section required for compliance: '## ModelAnnotation'",
        "Missing section required for compliance: '## InitialParameterization'",
        "Missing section required for compliance: '## Time'",
        "Missing section required for compliance: '## Footer'",
    ]
    assert {(w.code, w.severity, w.file) for w in warnings} == {
        ("GNN-W004", "warning", "m.md")
    }
    assert validate_compliance_sections(COMPLIANT) == []


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "model.md"
    path.write_text(content, encoding="utf-8")
    return path


def test_gnn_validate_reports_compliance_without_changing_the_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, PARSE_ONLY)
    assert cli_main(["validate", str(path), "--strict"]) == 0
    text = capsys.readouterr().out
    assert "compliance: missing required section(s) '## ModelAnnotation', " in text
    assert cli_main(["validate", str(path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["valid"] is True
    assert data["compliance"]["missing_sections"] == [
        "ModelAnnotation",
        "Time",
        "Footer",
    ]

    compliant = _write(tmp_path, COMPLIANT)
    assert cli_main(["validate", str(compliant)]) == 0
    assert "compliance" not in capsys.readouterr().out
    assert cli_main(["validate", str(compliant), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["compliance"] == {
        "level": "compliance",
        "compliant": True,
        "missing_sections": [],
    }


def test_cli_language_server_reports_compliance_warnings() -> None:
    diagnostics = cli_lsp.diagnose_text(PARSE_ONLY)
    w004 = [d for d in diagnostics if "GNN-W004" in d["message"]]
    assert [d["severity"] for d in w004] == [2, 2, 2]
    assert cli_lsp.diagnose_text(COMPLIANT) == []


class _Capture:
    """pygls 1.x publish surface that records the published diagnostics."""

    def __init__(self) -> None:
        self.published: list[Any] = []

    def publish_diagnostics(self, uri: str, diagnostics: list[Any]) -> None:
        self.published.extend(diagnostics)


def _pygls_messages(text: str) -> list[str] | None:
    """Messages the pygls server publishes, or None when pygls is absent."""
    from gnn.lsp import PYGLS_AVAILABLE, _publish_diagnostics, create_server

    if not PYGLS_AVAILABLE:
        assert create_server() is None
        return None
    server = _Capture()
    _publish_diagnostics(server, "file:///model.md", text)
    return [diagnostic.message for diagnostic in server.published]


def test_pygls_language_server_reports_compliance_warnings() -> None:
    messages = _pygls_messages(PARSE_ONLY)
    if messages is not None:
        assert len([m for m in messages if "GNN-W004" in m]) == 3
