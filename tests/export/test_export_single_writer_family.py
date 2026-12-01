"""One export writer family, and pickle output that does not use ``.pkl``.

``export.formatters`` and ``export.format_exporters`` used to hold two
implementations of the same writers. ``formatters`` is now the only writer
family; ``format_exporters`` keeps its Markdown section reader and its
``(ok, message)`` entry points, which write through ``formatters``. Pickle
exports use ``.pickle``: ``.pkl`` is Apple's PKL language, which GNN also
reads, and binary ``.pkl`` files from earlier runs still read as pickle.
"""

from __future__ import annotations

import json
import pickle  # nosec B403 - writes a test fixture
from pathlib import Path
from typing import Any

import pytest
from defusedxml import ElementTree

from gnn.export import format_exporters, formatters
from gnn.export.processor import export_single_gnn_file, validate_export_outputs
from gnn.export.registry import get_format_spec
from gnn.parsers.binary_parser import safe_pickle_load
from gnn.parsers.common import GNNFormat, detect_gnn_format_from_path

SOURCE = Path(__file__).parents[2] / "input/gnn_files/basics/static_perception.md"

ENTRY_POINTS = [
    "export_to_json_gnn",
    "export_to_xml_gnn",
    "export_to_python_pickle",
    "export_to_gexf",
    "export_to_graphml",
    "export_to_json_adjacency_list",
    "export_to_plaintext_summary",
    "export_to_plaintext_dsl",
]


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_entry_points_write_through_the_writer_family(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def writer(model: dict[str, Any], path: Path) -> bool:
        calls.append(path)
        return False

    monkeypatch.setattr(formatters, name, writer)
    ok, message = getattr(format_exporters, name)({"name": "M"}, str(tmp_path / "x"))
    assert (ok, calls) == (False, [tmp_path / "x"])
    assert "Failed" in message


def test_section_dictionary_reaches_every_graph_writer(tmp_path: Path) -> None:
    model = format_exporters._gnn_model_to_dict(str(SOURCE))
    ids = [entry["id"] for entry in model["statespaceblock"]]
    assert ids and model["connections"]

    gexf = tmp_path / "model.gexf"
    assert formatters.export_to_gexf(model, gexf)
    labels = {
        node.get("label")
        for node in ElementTree.parse(gexf).getroot().iter()
        if node.tag.endswith("node")
    }
    assert set(ids) <= labels

    adjacency = tmp_path / "adjacency.json"
    assert formatters.export_to_json_adjacency_list(model, adjacency)
    nodes = {node["id"] for node in json.loads(adjacency.read_text())["nodes"]}
    assert set(ids) <= nodes

    summary = tmp_path / "summary.txt"
    assert formatters.export_to_plaintext_summary(model, summary)
    text = summary.read_text(encoding="utf-8")
    assert f"Variables ({len(ids)}):" in text
    assert " -> " in text


def test_pickle_exports_use_the_pickle_extension(tmp_path: Path) -> None:
    spec = get_format_spec("pickle")
    assert spec is not None and spec["extension"] == ".pickle"

    result = export_single_gnn_file(SOURCE, tmp_path)
    assert result["success"], result
    written = tmp_path / f"{SOURCE.stem}.pickle"
    assert written.is_file()
    assert not list(tmp_path.glob("*.pkl"))
    assert detect_gnn_format_from_path(written) is GNNFormat.PICKLE
    with written.open("rb") as stream:
        assert safe_pickle_load(stream)["sections"]


def test_binary_pkl_from_earlier_runs_still_reads_as_pickle(tmp_path: Path) -> None:
    legacy = tmp_path / "model_pickle.pkl"
    legacy.write_bytes(pickle.dumps({"sections": {"ModelName": ["M"]}}))
    apple_pkl = tmp_path / "config.pkl"
    apple_pkl.write_text('name = "M"\n', encoding="utf-8")

    assert detect_gnn_format_from_path(legacy) is GNNFormat.PICKLE
    assert detect_gnn_format_from_path(apple_pkl) is GNNFormat.PKL

    manifest = {
        "files_exported": [
            {
                "file_name": "model.md",
                "success": True,
                "exports": {"pickle": {"success": True, "export_file": str(legacy)}},
            }
        ]
    }
    (tmp_path / "export_results.json").write_text(json.dumps(manifest))
    report = validate_export_outputs(tmp_path)
    assert report["success"], report
    assert report["checked"] == 1 and not report["invalid"]
