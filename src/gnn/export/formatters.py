#!/usr/bin/env python3
"""
Export writers for the GNN Processing Pipeline.

This is the single export writer family. Every writer takes the model data
and an output path and returns ``True`` on success; failures are logged and
return ``False``. ``export.registry`` dispatches to these writers, and
``export.format_exporters`` keeps its older ``(ok, message)`` call convention
as thin adapters over them.

The writers read either model shape the package produces:

- the Step 7 dictionary from ``processor.parse_gnn_content`` (``sections``
  as line lists, ``variables`` with ``name`` / ``type``, ``connections`` with
  ``source`` / ``target``), and
- the Markdown section dictionary from ``format_exporters._gnn_model_to_dict``
  (``raw_sections`` as text, ``statespaceblock`` entries with ``id``,
  ``connections`` with ``sources`` / ``targets``).
"""

import json
import logging
import pickle  # nosec B403
import re
import xml.etree.ElementTree as ET  # nosec B405
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Dict, List, cast

from defusedxml.minidom import parseString as _xml_parseString

try:
    import networkx as nx

    HAS_NETWORKX = True
except (ImportError, RecursionError, AttributeError, ValueError):
    nx = cast(Any, None)
    HAS_NETWORKX = False

logger = logging.getLogger(__name__)


def _configure_networkx() -> None:
    """Apply NetworkX environment workarounds on Python 3.13+ (called lazily)."""
    import os
    import sys

    if sys.version_info >= (3, 13):
        os.environ.pop("NETWORKX_AUTOMATIC_BACKENDS", None)
        os.environ["NETWORKX_CACHE_CONVERTED_GRAPHS"] = "1"


def _pretty_xml(root: ET.Element) -> str:
    """Pretty-print an ElementTree element to an XML string."""
    return str(_xml_parseString(ET.tostring(root)).toprettyxml(indent="  "))  # nosec B318


def _write_pretty_xml(
    root: ET.Element, output_file: Path, *, declaration: bool = True
) -> None:
    """Serialize ``root`` to a pretty-printed XML file at ``output_file``."""
    if declaration:
        content = _pretty_xml(root)
    else:
        ET.indent(root, space="  ")
        content = ET.tostring(root, encoding="unicode")
    output_file.write_text(content, encoding="utf-8")


def _dump_pickle(data: Any, output_file: Path) -> None:
    """Serialize ``data`` to a Python pickle file at ``output_file``."""
    with open(output_file, "wb") as f:
        pickle.dump(data, f)  # nosec B301


def _expanded_connections(
    parsed_content: dict[str, Any],
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Expand single endpoints and structured GNN connection groups."""
    for connection in parsed_content.get("connections", []):
        sources = connection.get(
            "source_variables", connection.get("sources", [connection.get("source")])
        )
        targets = connection.get(
            "target_variables", connection.get("targets", [connection.get("target")])
        )
        sources = [sources] if isinstance(sources, str) else sources or []
        targets = [targets] if isinstance(targets, str) else targets or []
        for source in sources:
            for target in targets:
                if (
                    isinstance(source, str)
                    and source
                    and isinstance(target, str)
                    and target
                ):
                    yield source, target, connection


def _connection_pairs(parsed_content: Dict[str, Any]) -> Iterator[tuple[str, str]]:
    for source, target, _ in _expanded_connections(parsed_content):
        yield source, target


def _variable_entries(model_data: Dict[str, Any]) -> List[tuple[str, str]]:
    """Return ``(name, type)`` for each declared variable of either shape.

    Variables may also be bare names, as in ``gnn.parse_gnn_file`` results.
    """
    entries = [
        (str(var.get("name", "")), str(var.get("type", var.get("data_type", ""))))
        if isinstance(var, dict)
        else (var, "")
        for var in model_data.get("variables", [])
        if isinstance(var, (dict, str))
    ]
    entries.extend(
        (str(entry["id"]), str(entry.get("type", "")))
        for entry in model_data.get("statespaceblock", [])
        if isinstance(entry, dict) and entry.get("id")
    )
    return entries


def _section_lines(model_data: Dict[str, Any]) -> Dict[str, List[str]]:
    """Return each section as a list of lines (``sections`` or ``raw_sections``).

    A list of section names, as in ``gnn.parse_gnn_file`` results, gives
    sections without lines.
    """
    sections = model_data.get("sections") or model_data.get("raw_sections") or {}
    if isinstance(sections, list):
        return {str(name): [] for name in sections}
    if not isinstance(sections, dict):
        return {}
    return {
        str(name): content.splitlines()
        if isinstance(content, str)
        else [str(line) for line in content]
        for name, content in sections.items()
    }


def _graph_structure(
    parsed_content: Dict[str, Any], *, source_ids: bool = False
) -> tuple[Dict[str, str], list[tuple[str, str]]]:
    """Resolve connection names to emitted graph IDs in stable source order."""
    names = dict.fromkeys(name for name, _ in _variable_entries(parsed_content))
    connections = list(_connection_pairs(parsed_content))
    for source, target in connections:
        names.setdefault(source, None)
        names.setdefault(target, None)
    nodes = {
        name: name if source_ids else f"n{index}"
        for index, name in enumerate(
            name for name in names if isinstance(name, str) and name
        )
    }
    return nodes, connections


def _networkx_graph(model_data: dict[str, Any]) -> "nx.DiGraph":
    """Build the attributed graph used by the documented Markdown writers."""
    _configure_networkx()
    graph = nx.DiGraph(name=model_data.get("name", "GNN_Model"))
    for entry in model_data.get("variables", []):
        if isinstance(entry, str) and entry:
            graph.add_node(entry)
        elif isinstance(entry, dict) and entry.get("name"):
            attrs = {key: val for key, val in entry.items() if key != "name"}
            graph.add_node(entry["name"], **attrs)
    for entry in model_data.get("statespaceblock", []):
        if isinstance(entry, dict) and "id" in entry:
            graph.add_node(
                entry["id"], **{key: val for key, val in entry.items() if key != "id"}
            )
    endpoints = {
        "source",
        "target",
        "sources",
        "targets",
        "source_variables",
        "target_variables",
        "attributes",
    }
    for source, target, connection in _expanded_connections(model_data):
        attrs = dict(connection.get("attributes") or {})
        attrs.update(
            {key: value for key, value in connection.items() if key not in endpoints}
        )
        if "sources" in connection or "targets" in connection:
            attrs["operator"] = connection.get("operator", "-")
        if not graph.has_node(source):
            graph.add_node(source, label=source)
        if not graph.has_node(target):
            graph.add_node(target, label=target)
        graph.add_edge(source, target, **attrs)
    return graph


def _xml_tag(value: str) -> str:
    tag = re.sub(r"[^a-zA-Z0-9_.-]", "_", value)
    return tag if tag and (tag[0].isalpha() or tag[0] == "_") else "_" + tag


def _recursive_model_xml(tag: str, value: Any) -> ET.Element:
    element = ET.Element(tag)
    if isinstance(value, dict):
        for key, child in value.items():
            element.append(_recursive_model_xml(_xml_tag(str(key)), child))
    elif isinstance(value, list):
        for child in value:
            element.append(_recursive_model_xml(f"{tag}_item", child))
    else:
        element.text = str(value)
    return element


def export_to_json(parsed_content: Dict[str, Any], output_file: Path) -> bool:
    """Export parsed content to JSON format."""
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(parsed_content, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.warning("export_to_json failed: %s", e)
        return False


def export_to_xml(parsed_content: Dict[str, Any], output_file: Path) -> bool:
    """Export parsed content to XML format."""
    try:
        # Create root element
        root = ET.Element("gnn_model")

        # Add sections
        sections_elem = ET.SubElement(root, "sections")
        sections = parsed_content.get("sections") or parsed_content.get(
            "raw_sections", {}
        )
        for section_name, section_content in sections.items():
            section_elem = ET.SubElement(sections_elem, "section")
            section_elem.set("name", section_name)
            lines = (
                section_content.splitlines()
                if isinstance(section_content, str)
                else section_content
            )
            for line in lines:
                line_elem = ET.SubElement(section_elem, "line")
                line_elem.text = line

        # Add variables
        variables_elem = ET.SubElement(root, "variables")
        for var in parsed_content.get("variables", []):
            var_elem = ET.SubElement(variables_elem, "variable")
            var_elem.set("name", var.get("name", ""))
            var_elem.set("type", var.get("type", var.get("data_type", "")))

        # Add connections
        connections_elem = ET.SubElement(root, "connections")
        for source, target in _connection_pairs(parsed_content):
            conn_elem = ET.SubElement(connections_elem, "connection")
            conn_elem.set("source", source)
            conn_elem.set("target", target)

        # Write XML
        xml_str = _xml_parseString(ET.tostring(root)).toprettyxml(indent="  ")  # nosec B318
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(xml_str)

        return True
    except Exception as e:
        logger.warning("export_to_xml failed: %s", e)
        return False


def export_to_graphml(
    parsed_content: Dict[str, Any],
    output_file: Path,
    *,
    preserve_source_graph: bool = False,
) -> bool:
    """Export parsed content to GraphML format."""
    try:
        if preserve_source_graph and HAS_NETWORKX:
            nx.write_graphml(_networkx_graph(parsed_content), output_file)
            return True
        node_ids, connections = _graph_structure(
            parsed_content, source_ids=preserve_source_graph
        )
        root = ET.Element("graphml")
        root.set("xmlns", "http://graphml.graphdrawing.org/xmlns")

        # Add key definitions
        key_id = ET.SubElement(root, "key")
        key_id.set("id", "d0")
        key_id.set("for", "node")
        key_id.set("attr.name", "label")
        key_id.set("attr.type", "string")

        key_weight = ET.SubElement(root, "key")
        key_weight.set("id", "d1")
        key_weight.set("for", "edge")
        key_weight.set("attr.name", "weight")
        key_weight.set("attr.type", "double")

        # Create graph
        graph = ET.SubElement(root, "graph")
        graph.set("id", "G")
        graph.set("edgedefault", "directed")

        # Add nodes (variables)
        for name, node_id in node_ids.items():
            node = ET.SubElement(graph, "node")
            node.set("id", node_id)
            data = ET.SubElement(node, "data")
            data.set("key", "d0")
            data.text = name

        # Add edges (connections)
        for i, (source, target) in enumerate(connections):
            edge = ET.SubElement(graph, "edge")
            edge.set("id", f"e{i}")
            edge.set("source", node_ids[source])
            edge.set("target", node_ids[target])

        # Write GraphML
        xml_str = _xml_parseString(ET.tostring(root)).toprettyxml(indent="  ")  # nosec B318
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(xml_str)

        return True
    except Exception as e:
        logger.warning("export_to_graphml failed: %s", e)
        return False


def export_to_gexf(
    parsed_content: Dict[str, Any],
    output_file: Path,
    *,
    preserve_source_graph: bool = False,
) -> bool:
    """Export parsed content to GEXF format."""
    try:
        if preserve_source_graph and HAS_NETWORKX:
            nx.write_gexf(_networkx_graph(parsed_content), output_file)
            return True
        node_ids, connections = _graph_structure(
            parsed_content, source_ids=preserve_source_graph
        )
        root = ET.Element("gexf")
        root.set("xmlns", "http://www.gexf.net/1.2draft")
        root.set("version", "1.2")

        # Add meta
        meta = ET.SubElement(root, "meta")
        meta.set("lastmodifieddate", "2024-01-01")
        creator = ET.SubElement(meta, "creator")
        creator.text = "GNN Pipeline"
        description = ET.SubElement(meta, "description")
        description.text = "GNN Model Export"

        # Create graph
        graph = ET.SubElement(root, "graph")
        graph.set("mode", "static")
        graph.set("defaultedgetype", "directed")

        # Add nodes
        nodes = ET.SubElement(graph, "nodes")
        for name, node_id in node_ids.items():
            node = ET.SubElement(nodes, "node")
            node.set("id", node_id)
            node.set("label", name)

        # Add edges
        edges = ET.SubElement(graph, "edges")
        for i, (source, target) in enumerate(connections):
            edge = ET.SubElement(edges, "edge")
            edge.set("id", f"e{i}")
            edge.set("source", node_ids[source])
            edge.set("target", node_ids[target])

        # Write GEXF
        xml_str = _xml_parseString(ET.tostring(root)).toprettyxml(indent="  ")  # nosec B318
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(xml_str)

        return True
    except Exception as e:
        logger.warning("export_to_gexf failed: %s", e)
        return False


def export_to_pickle(parsed_content: Any, output_file: Path) -> bool:
    """Export parsed content to pickle format."""
    try:
        _dump_pickle(parsed_content, output_file)
        return True
    except Exception as e:
        logger.warning("export_to_pickle failed: %s", e)
        return False


def export_to_json_gnn(model_data: Dict[str, Any], output_file: Path) -> bool:
    """Export GNN model data to JSON format."""
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(model_data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.warning("export_to_json_gnn failed: %s", e)
        return False


def export_to_xml_gnn(
    model_data: Dict[str, Any], output_file: Path, *, recursive_model: bool = False
) -> bool:
    """Export GNN model data to XML format."""
    try:
        if recursive_model:
            tag = _xml_tag(model_data.get("name", "gnn_model"))
            root = _recursive_model_xml(tag, model_data)
            _write_pretty_xml(root, output_file, declaration=False)
            return True
        # Create root element
        root = ET.Element("gnn_model")
        root.set("version", "1.0")

        # Add metadata
        metadata = ET.SubElement(root, "metadata")
        for key, value in model_data.get("metadata", {}).items():
            meta_elem = ET.SubElement(metadata, key)
            meta_elem.text = str(value)

        # Add model type
        model_type = ET.SubElement(root, "model_type")
        model_type.text = model_data.get("model_type", "gnn")

        # Add sections
        sections_elem = ET.SubElement(root, "sections")
        for section_name, lines in _section_lines(model_data).items():
            section_elem = ET.SubElement(sections_elem, "section")
            section_elem.set("name", section_name)
            for line in lines:
                line_elem = ET.SubElement(section_elem, "line")
                line_elem.text = line

        # Add variables
        variables_elem = ET.SubElement(root, "variables")
        for name, var_type in _variable_entries(model_data):
            var_elem = ET.SubElement(variables_elem, "variable")
            var_elem.set("name", name)
            var_elem.set("type", var_type)

        # Add connections
        connections_elem = ET.SubElement(root, "connections")
        for source, target in _connection_pairs(model_data):
            conn_elem = ET.SubElement(connections_elem, "connection")
            conn_elem.set("source", source)
            conn_elem.set("target", target)

        # Write XML
        _write_pretty_xml(root, output_file)

        return True
    except Exception as e:
        logger.warning("export_to_xml_gnn failed: %s", e)
        return False


def export_to_python_pickle(model_data: Dict[str, Any], output_file: Path) -> bool:
    """Export GNN model data to Python pickle format."""
    try:
        _dump_pickle(model_data, output_file)
        return True
    except Exception as e:
        logger.warning("export_to_python_pickle failed: %s", e)
        return False


def export_to_plaintext_summary(model_data: Dict[str, Any], output_file: Path) -> bool:
    """Export GNN model data to plaintext summary format."""
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("GNN Model Summary\n")
            f.write("=" * 50 + "\n\n")

            # Model type
            f.write(f"Model Type: {model_data.get('model_type', 'gnn')}\n\n")

            # Variables
            variables = _variable_entries(model_data)
            f.write(f"Variables ({len(variables)}):\n")
            for name, var_type in variables:
                f.write(f"  - {name}: {var_type}\n")
            f.write("\n")

            # Connections
            connections = list(_connection_pairs(model_data))
            f.write(f"Connections ({len(connections)}):\n")
            for source, target in connections:
                f.write(f"  - {source} -> {target}\n")
            f.write("\n")

            # Sections
            sections = _section_lines(model_data)
            f.write(f"Sections ({len(sections)}):\n")
            for section_name, lines in sections.items():
                f.write(f"  - {section_name}: {len(lines)} lines\n")

        return True
    except Exception as e:
        logger.warning("export_to_plaintext_summary failed: %s", e)
        return False


def export_to_plaintext_dsl(model_data: Dict[str, Any], output_file: Path) -> bool:
    """Export GNN model data to plaintext DSL format."""
    try:
        source = model_data.get("raw_content")
        if isinstance(source, str) and source:
            output_file.write_bytes(source.encode("utf-8"))
            return True

        raw_sections = model_data.get("raw_sections")
        sections = raw_sections or model_data.get("sections", {})
        with open(output_file, "w", encoding="utf-8", newline="") as f:
            f.write("# GNN Model\n\n")

            # Saved model summaries may carry only a subset of the authored sections.
            if not raw_sections:
                variables = model_data.get("variables", [])
                if variables:
                    f.write("## Variables\n\n")
                    for var in variables:
                        f.write(f"{var.get('name', '')}: {var.get('type', '')}\n")
                    f.write("\n")
                if "Connections" not in sections:
                    endpoints = list(_connection_pairs(model_data))
                    if endpoints:
                        f.write("## Connections\n\n")
                        for left, right in endpoints:
                            f.write(f"{left} -> {right}\n")
                        f.write("\n")

            for section_name, section_content in sections.items():
                f.write(f"## {section_name}\n\n")
                body = (
                    section_content
                    if isinstance(section_content, str)
                    else "\n".join(map(str, section_content))
                )
                f.write(body + "\n\n")

        return True
    except Exception as e:
        logger.warning("export_to_plaintext_dsl failed: %s", e)
        return False


def export_to_json_adjacency_list(
    model_data: Dict[str, Any], output_file: Path
) -> bool:
    """Export the model graph as NetworkX JSON adjacency data.

    Nodes are variable names and edges are connections. Requires the
    optional ``networkx`` dependency; without it the writer returns ``False``.
    """
    if not HAS_NETWORKX:
        logger.warning("export_to_json_adjacency_list requires NetworkX")
        return False
    try:
        adjacency = nx.readwrite.json_graph.adjacency_data(_networkx_graph(model_data))
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(adjacency, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.warning("export_to_json_adjacency_list failed: %s", e)
        return False
