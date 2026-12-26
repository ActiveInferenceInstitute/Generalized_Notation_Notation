"""Regression tests for ``scripts/check_mcp_skills_health.py``.

Check module skills and local registry dispatch without starting a server or
calling external tools.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import load_module_from_path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_mcp_skills_health.py"


def _load() -> Any:
    return load_module_from_path("check_mcp_skills_health", SCRIPT)


@pytest.fixture(scope="module")
def checker() -> Any:
    return _load()


def test_dispatch_failures_are_not_input_validation(checker: Any) -> None:
    from gnn.mcp import MCP, MCPToolExecutionError, MCPToolNotFoundError
    from gnn.mcp.exceptions import MCPInvalidParamsError

    registry = MCP()
    schema = {
        "type": "object",
        "properties": {"s": {"type": "string"}},
        "required": ["s"],
    }
    registry.register_tool("decode", json.loads, schema=schema)
    assert checker._dispatch_status(registry, "decode", {}) == "validation"
    with pytest.raises(MCPToolNotFoundError):
        checker._dispatch_status(registry, "missing", {})
    with pytest.raises(MCPToolExecutionError):
        checker._dispatch_status(registry, "decode", schema)
    wrong = {"type": "object", "properties": {"text": {"type": "string"}}}
    registry.register_tool("bad_binding", json.JSONDecoder().decode, schema=wrong)
    with pytest.raises(MCPInvalidParamsError, match="unexpected keyword"):
        checker._dispatch_status(registry, "bad_binding", wrong)
    for payload, status in (("{}", "ok"), ('{"success": false}', "graceful")):
        args = {"properties": {"s": {"default": payload}}}
        assert checker._dispatch_status(registry, "decode", args) == status
    with pytest.raises(SystemExit) as error:
        checker.main(["--strict", "--mcp-only", "--skills-only"])
    assert error.value.code == 2


def test_skills_resolvability_clean(checker: Any, tmp_path: Path) -> None:
    """Check real root and nested modules and a missing nested command."""
    skills = sorted(checker.SRC.rglob("SKILL.md"))
    assert checker.SRC / "SKILL.md" in skills
    assert len(skills) >= 30
    total_checks = 0
    for skill in skills:
        rel = skill.relative_to(checker.REPO)
        findings, checks = checker._resolvability_findings(skill, rel)
        total_checks += checks
        assert findings == [], f"{rel}: {findings}"
    assert total_checks >= 100

    example = tmp_path / "SKILL.md"
    example.write_text(
        "uv run python src/gnn/main.py\npython3.15 src/gnn/missing.py\n"
        'uv run python "src/gnn/sub dir/missing.py"\n'
        "python 'src/gnn/sub dir/other.py'\n"
        "python src/gnn/sub.v2/missing.py\n"
        "python './src/gnn/3_gnn.py'\n"
        'python "src/gnn/${STEP}.py"\n'
        "python src/gnn/$STEP.py\n"
        "python src/gnn/step_*.py\n"
        "python 'src/gnn/prefix.py'${STEP}.py\n"
        'python "src/gnn/prefix.py"*.py\n'
        'python "src/gnn/$(basename file).py"\n'
        "python 'src/gnn/${STEP}.py'\n",
        encoding="utf-8",
    )
    findings, checks = checker._resolvability_findings(example, Path("SKILL.md"))
    assert checks == 7
    assert findings == [
        "SKILL.md: documented command script src/gnn/missing.py missing",
        "SKILL.md: documented command script src/gnn/sub dir/missing.py missing",
        "SKILL.md: documented command script src/gnn/sub dir/other.py missing",
        "SKILL.md: documented command script src/gnn/sub.v2/missing.py missing",
        "SKILL.md: documented command script src/gnn/${STEP}.py missing",
    ]


def test_resolve_known_symbols(checker: Any) -> None:
    """Sanity: _resolve distinguishes present from absent exports."""
    assert checker._resolve("gnn", "parse_gnn_file")
    assert checker._resolve("gnn.analysis", "process_analysis")
    assert not checker._resolve("gnn", "DefinitelyNotASymbol")


def test_key_export_resolves_on_module_package(checker: Any) -> None:
    """Key Exports resolve against the module package (or its submodules)."""
    analysis_dir = checker.SRC / "analysis"
    assert checker._module_package_resolve(analysis_dir, "process_analysis")
