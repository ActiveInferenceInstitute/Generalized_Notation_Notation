# Export Module Specification

## Overview

Multi-format export generation from parsed GNN models. Pipeline Step 7.

## Architecture

The export module uses a layered design:

- **`processor.py`** — Orchestrates multi-file and multi-format export workflows (`process_export`, `generate_exports`, `export_single_gnn_file`, `export_model`, `export_gnn_model`). Includes a built-in GNN content parser (`parse_gnn_content`) and `_gnn_model_to_dict`.
- **`formatters.py`** — The single export writer family. Each writer takes a data dict and an output `Path` and returns `bool` for success; failures are logged. Writers read the Step 7 dictionary from `parse_gnn_content` and the Markdown section dictionary from `format_exporters._gnn_model_to_dict`. The adjacency writer requires NetworkX. The compatibility graph writers use it for attributed graphs.
- **`format_exporters.py`** — The Markdown section reader `_gnn_model_to_dict` and the `export_to_*` entry points with the `(ok, message)` call convention, which write through `formatters`. It holds no writer implementations.
- **`utils.py`** — Module introspection (`get_module_info`, `get_supported_formats`).
- **`mcp.py`** — Model Context Protocol tool registrations.

## Export Formats

| Format | Extension | Module | Notes |
| XML | `.xml` | formatters | Hierarchical; pretty-printed |
| JSON | `.json` | formatters | Human-readable, portable |
| GraphML | `.graphml` | formatters | Built directly; no NetworkX needed |
| GEXF | `.gexf` | formatters | Gephi-compatible; no NetworkX needed |
| JSON adjacency list | `.json` | formatters | NetworkX adjacency data; requires NetworkX; not a registry format |
| Pickle | `.pickle` | formatters | Python binary serialization |
| Plaintext Summary | `.txt` | formatters | Human-readable model summary |
| Plaintext DSL | `.dsl` | formatters | Round-trip GNN-like text |

Pickle output uses `.pickle`. `.pkl` is the extension of Apple's PKL language,
which GNN also parses and serializes (`GNNFormat.PKL`). Export validation still
reads a `.pkl` file recorded in an export manifest as a pickle, and the parsers
route a `.pkl` file whose bytes are a binary pickle to `GNNFormat.PICKLE`. The
explicit `export_to_python_pickle` writer accepts either filename.

## Key Exports

```python
from gnn.export import generate_exports, export_single_gnn_file, export_model
from gnn.export import get_supported_formats, get_module_info
```

## Dependencies

- **Required**: `json`, `xml.etree.ElementTree`, `pickle`, `pathlib`
- **Optional**: `networkx` (for GraphML/GEXF graph exports)

## Testing

```bash
uv run --extra dev python -m pytest tests/export/ -v
```


---
## Documentation
- **[README](README.md)**: Module Overview
- **[AGENTS](AGENTS.md)**: Agentic Workflows
- **[SPEC](SPEC.md)**: Architectural Specification
- **[SKILL](SKILL.md)**: Capability API
