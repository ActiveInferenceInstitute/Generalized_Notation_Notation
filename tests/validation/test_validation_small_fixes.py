"""Validation MCP connection counting and single duplicate-variable report."""

from __future__ import annotations

from pathlib import Path

from gnn.type_checker import GNNTypeChecker
from gnn.validation.mcp import validate_gnn_file_mcp

ROOT = Path(__file__).resolve().parents[2]


def test_mcp_counts_canonical_connections() -> None:
    path = ROOT / "input" / "gnn_files" / "discrete" / "simple_mdp.md"
    result = validate_gnn_file_mcp(str(path), "strict")
    assert result["success"]
    assert result["connections_count"] == 10
    assert "No connections defined in GNN model" not in result["warnings"]


def test_mcp_still_warns_when_connections_are_missing(tmp_path: Path) -> None:
    path = tmp_path / "no_edges.md"
    path.write_text(
        "## ModelName\nNo edges\n\n## StateSpaceBlock\ns[2,1,type=float]\n\n"
        "## Connections\n",
        encoding="utf-8",
    )
    result = validate_gnn_file_mcp(str(path), "strict")
    assert result["connections_count"] == 0
    assert "No connections defined in GNN model" in result["warnings"]


def test_duplicate_variable_is_reported_once() -> None:
    content = "## StateSpaceBlock\ns[3,1,type=float]\ns[3,1,type=float]\n"
    errors = GNNTypeChecker().validate_content(content)["errors"]
    duplicates = [error for error in errors if "uplicate" in error]
    assert duplicates == ["[GNN-E004] Duplicate variable declaration: 's' at line 3"]
