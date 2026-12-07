#!/usr/bin/env python3
"""
Multi-Model File Support — Split and parse multiple models per GNN file.

Provides:
  - split_models(): splits on `---` horizontal rules
  - parse_multimodel(): parses each block independently
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# The splitter lives with the parsers (which also need it) and is
# re-exported here under its historical names.
from gnn.parsers.model_blocks import _MODEL_SEPARATOR as _MODEL_SEPARATOR
from gnn.parsers.model_blocks import split_models as split_models


def parse_multimodel(
    content: str,
    file_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Parse all models in a (possibly multi-model) GNN file.

    Args:
        content: Full file content.
        file_path: Optional source file for error reporting.

    Returns:
        List of parsed model dicts, each containing:
          - variables: list of parsed variables
          - connections: list of parsed connections
          - errors: list of parse errors
          - model_index: 0-based index within file
    """
    from gnn.schema import parse_connections, parse_state_space

    model_blocks = split_models(content)
    results: list[Any] = []

    for i, block in enumerate(model_blocks):
        model_file = f"{file_path}#model{i}" if file_path else f"model{i}"

        variables, var_errors = parse_state_space(block, file_path=model_file)
        var_names = {v.name for v in variables}
        connections, conn_errors = parse_connections(
            block, known_variables=var_names, file_path=model_file
        )

        results.append(
            {
                "model_index": i,
                "variables": [
                    {
                        "name": v.name,
                        "dimensions": v.dimensions,
                        "dtype": v.dtype,
                        "default": v.default,
                    }
                    for v in variables
                ],
                "connections": [
                    {
                        "source": c.source,
                        "target": c.target,
                        "directed": c.directed,
                        "label": c.label,
                        "line": c.line,
                    }
                    for c in connections
                ],
                "errors": [str(e) for e in var_errors + conn_errors],
                "variable_count": len(variables),
                "connection_count": len(connections),
            }
        )

    return results
