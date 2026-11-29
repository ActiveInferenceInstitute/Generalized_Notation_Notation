#!/usr/bin/env python3
"""Coverage for the standalone MCP tool modules in export/, model_registry/, and cli/.

These three ``*_mcp.py`` modules (``src/export/mcp.py``, ``src/model_registry/mcp.py``,
``src/cli/mcp.py``) define MCP tool handlers plus a ``register_tools``/``register``
registration entry point, but were previously never imported by any test
(coverage: "module never imported"). These tests exercise each handler and the
registration path directly so the documented MCP surfaces are pinned.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class _FakeRegistry:
    """A minimal stand-in for the MCP registry (register_tool + execute)."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def register_tool(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.tools[name] = (args, kwargs)

    def has(self, name: str) -> bool:
        return name in self.tools


class _FakeMCP:
    """A minimal MCP-instance stand-in used by register_tools(mcp_instance)."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def register_tool(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.tools[name] = (args, kwargs)

    def has(self, name: str) -> bool:
        return name in self.tools


# ---------------------------------------------------------------------------
# export/mcp.py
# ---------------------------------------------------------------------------


def test_export_mcp_list_formats() -> None:
    from gnn.export.mcp import list_export_formats_mcp

    result = list_export_formats_mcp()
    assert result["success"] is True
    assert "json" in result["formats"]
    assert "xml" in result["formats"]


def test_export_mcp_registry_error_is_not_a_capability_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gnn.export import mcp

    def unavailable() -> list[str]:
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(mcp, "get_supported_formats", unavailable)
    assert mcp.list_export_formats_mcp() == {
        "success": False,
        "error": "registry unavailable",
    }


def test_export_mcp_single_file_reports_only_current_selected_artifacts(
    tmp_path: Path,
) -> None:
    from gnn.export.mcp import export_single_file_mcp

    source = tmp_path / "selected.md"
    shutil.copyfile(SRC / "input/gnn_files/discrete/simple_mdp.md", source)
    out = tmp_path / "out"
    old_step3 = out / "3_gnn_output" / "gnn_processing_results.json"
    old_step3.parent.mkdir(parents=True)
    old_step3.write_text("invalid previous Step 3 receipt", encoding="utf-8")
    foreign = out / "selected" / "selected_xml.xml"
    foreign.parent.mkdir()
    foreign.write_text("previous export", encoding="utf-8")
    (out / "export_results.json").write_text("{}", encoding="utf-8")

    result = export_single_file_mcp(str(source), str(out), ["json"])

    emitted = out / "selected" / "selected_json.json"
    assert result["success"] is True, result
    assert result["formats_requested"] == ["json"]
    assert list(result["exports"]) == ["json"]
    assert result["output_files"] == [str(emitted)]
    assert (
        json.loads(emitted.read_text(encoding="utf-8"))["_gnn_provenance"][
            "source_sha256"
        ]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert foreign.read_text(encoding="utf-8") == "previous export"
    assert old_step3.read_text(encoding="utf-8") == "invalid previous Step 3 receipt"


def test_export_mcp_single_file_reports_unknown_format_and_retains_valid_output(
    tmp_path: Path,
) -> None:
    from gnn.export.mcp import export_single_file_mcp

    source = SRC / "input/gnn_files/discrete/simple_mdp.md"
    out = tmp_path / "out"
    result = export_single_file_mcp(str(source), str(out), ["txt", "missing"])

    assert result["success"] is False
    assert result["error"] == "Unsupported format: missing"
    assert result["exports"]["missing"]["success"] is False
    assert result["output_files"] == [str(out / "simple_mdp/simple_mdp_txt.txt")]
    assert Path(result["output_files"][0]).is_file()


def test_export_mcp_invalid_source_does_not_return_stale_receipt(
    tmp_path: Path,
) -> None:
    from gnn.export.mcp import export_single_file_mcp

    source = tmp_path / "bad.md"
    source.write_text("No model sections", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "export_results.json").write_text('{"files_exported": []}', encoding="utf-8")
    result = export_single_file_mcp(str(source), str(out), ["json"])

    assert result["success"] is False
    assert "parsing failed" in result["error"]
    assert not result.get("output_files")


def test_export_mcp_validate_format() -> None:
    from gnn.export.mcp import validate_export_format_mcp

    ok = validate_export_format_mcp("json")
    assert ok["success"] is True
    assert ok["format"] == "json"
    assert ok["is_valid"] is True

    bad = validate_export_format_mcp("not_a_real_format_xyz")
    assert bad["success"] is True
    assert bad["is_valid"] is False


def test_export_mcp_process_directory(tmp_path: Path) -> None:
    from gnn.export.mcp import process_export_mcp

    target = tmp_path / "input"
    target.mkdir()
    (target / "model.md").write_text("## ModelName\nDemo\n", encoding="utf-8")
    out = tmp_path / "out"

    result = process_export_mcp(str(target), str(out))
    # Missing GNN processing results -> not a hard crash; a structured result.
    assert isinstance(result, dict)
    assert "success" in result


def test_export_mcp_register_tools() -> None:
    from gnn.export.mcp import register_tools

    mcp = _FakeMCP()
    register_tools(mcp)
    assert mcp.has("process_export")
    assert mcp.has("list_export_formats")
    assert mcp.has("validate_export_format")
    assert mcp.has("export_single_gnn_file")


# ---------------------------------------------------------------------------
# model_registry/mcp.py
# ---------------------------------------------------------------------------


def test_model_registry_mcp_register_and_list(tmp_path: Path) -> None:
    from gnn.model_registry.mcp import list_models, register_model

    model_file = tmp_path / "demo_model.md"
    model_file.write_text("## ModelName\nDemo\n", encoding="utf-8")
    registry_path = tmp_path / "registry" / "registry.json"

    result = register_model(str(model_file), str(registry_path))
    # Model registration may require a parsable GNN; either outcome must be a
    # structured result (success or explicit error), not an exception.
    assert isinstance(result, dict)
    assert "status" in result

    listing = list_models(registry_path=str(registry_path))
    # list_models returns a list of model entries.
    assert isinstance(listing, list)


def test_model_registry_mcp_get_and_search(tmp_path: Path) -> None:
    from gnn.model_registry.mcp import get_model, search_models

    registry_path = tmp_path / "registry" / "registry.json"
    result = get_model("missing_model", registry_path=str(registry_path))
    assert isinstance(result, dict)

    search = search_models("demo", registry_path=str(registry_path))
    assert isinstance(search, list)


def test_model_registry_mcp_register_tools() -> None:
    from gnn.model_registry.mcp import register_tools

    registry = _FakeRegistry()
    ok = register_tools(registry)
    assert ok is True
    assert registry.has("model_registry.register_model")
    assert registry.has("model_registry.list_models")


# ---------------------------------------------------------------------------
# cli/mcp.py
# ---------------------------------------------------------------------------


def test_cli_mcp_health_and_preflight() -> None:
    from gnn.cli.mcp import cli_health_check, cli_preflight

    health = cli_health_check()
    assert isinstance(health, dict)

    preflight = cli_preflight()
    assert isinstance(preflight, dict)


def test_cli_mcp_register_tools() -> None:
    from gnn.cli.mcp import register_tools

    mcp = _FakeMCP()
    register_tools(mcp)
    assert mcp.has("cli.health")
    assert mcp.has("cli.preflight")
