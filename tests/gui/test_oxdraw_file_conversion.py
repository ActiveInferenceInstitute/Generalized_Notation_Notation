"""oxdraw file conversion reads models through GNN's canonical parser.

The converter used to read files through a regex section summary that has no
model name, no ontology terms and no connections, so every diagram it wrote
from a file was "Untitled Model" with zero edges.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.gui.oxdraw.mermaid_converter import convert_gnn_file_to_mermaid, load_gnn_model
from gnn.gui.oxdraw.mermaid_parser import mermaid_to_gnn
from gnn.parsers.markdown_parser import MarkdownGNNParser

REPO = Path(__file__).resolve().parents[2]
SIMPLE_MDP = REPO / "input" / "gnn_files" / "discrete" / "simple_mdp.md"

GROUPED = """## GNNSection
Grouped

## GNNVersionAndFlags
GNN v1

## ModelName
Grouped Edges

## StateSpaceBlock
a[2,type=float]
b[2,type=float]
c[2,type=float]

## Connections
(a,b)>c
c-a

## ActInfOntologyAnnotation
a=HiddenState

## Time
Static

## Footer
Grouped Edges
"""


def _pair_count(path: Path) -> int:
    model = MarkdownGNNParser().parse_file(str(path)).model
    return sum(
        len(conn.source_variables) * len(conn.target_variables)
        for conn in model.connections
    )


def test_real_model_keeps_name_variables_and_every_edge() -> None:
    model = load_gnn_model(SIMPLE_MDP)
    assert model["model_name"] == "Simple MDP Agent"
    assert model["variables"]["A"]["ontology_mapping"] == "LikelihoodMatrix"
    assert model["variables"]["B"]["dimensions"] == [4, 4, 4]
    assert len(model["connections"]) == _pair_count(SIMPLE_MDP) > 0

    diagram = convert_gnn_file_to_mermaid(SIMPLE_MDP)
    assert "%% GNN Model: Simple MDP Agent" in diagram
    assert "D ==> s" in diagram

    restored = mermaid_to_gnn(diagram)
    assert restored["model_name"] == "Simple MDP Agent"
    assert set(restored["variables"]) == set(model["variables"])
    assert len(restored["connections"]) == len(model["connections"])


def test_grouped_connections_become_one_edge_per_pair(tmp_path: Path) -> None:
    path = tmp_path / "grouped.md"
    path.write_text(GROUPED, encoding="utf-8")
    model = load_gnn_model(path)
    edges = {(c["source"], c["target"], c["symbol"]) for c in model["connections"]}
    assert edges == {("a", "c", ">"), ("b", "c", ">"), ("c", "a", "-")}
    assert model["variables"]["a"]["ontology_mapping"] == "HiddenState"

    output = tmp_path / "grouped.mmd"
    diagram = convert_gnn_file_to_mermaid(path, output)
    assert output.read_text(encoding="utf-8") == diagram
    assert "a ==> c" in diagram and "b ==> c" in diagram


def test_undeclared_references_become_marked_nodes(tmp_path: Path) -> None:
    path = tmp_path / "sketch.md"
    path.write_text(
        "# Sketch\n\n## ActInfOntologyAnnotation\ns = HiddenState\n\n"
        "## Connections\ns>o\n",
        encoding="utf-8",
    )
    model = load_gnn_model(path)
    assert list(model["variables"]) == ["s", "o"]
    assert model["variables"]["s"]["declared"] is False
    assert model["variables"]["s"]["ontology_mapping"] == "HiddenState"
    assert model["variables"]["o"]["dimensions"] == []
    assert [(c["source"], c["target"]) for c in model["connections"]] == [("s", "o")]


def test_unparseable_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot parse"):
        load_gnn_model(path)
