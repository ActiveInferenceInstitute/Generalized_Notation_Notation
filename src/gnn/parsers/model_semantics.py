"""Versioned GNN model projection for deterministic semantic comparisons."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .common import ASTNode, GNNInternalRepresentation

SEMANTIC_MODEL_SCHEMA = "gnn-model-semantics/v1"


def _encode(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _value(value: Any) -> Any:
    if isinstance(value, Enum):
        return _value(value.value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Semantic model values must be finite")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _value(item) for key, item in value.items()}
    raise ValueError(f"Unsupported semantic model value: {type(value).__name__}")


def _node(node: ASTNode | Mapping[str, Any], *fields: str) -> dict[str, Any]:
    fields = (*fields, "metadata")
    if isinstance(node, Mapping):
        return {field: _value(node[field]) for field in fields}
    return {field: _value(getattr(node, field)) for field in fields}


def semantic_projection(model: GNNInternalRepresentation) -> dict[str, Any]:
    """Project authored model fields without generated identity or timestamps.

    Mapping order, declaration order for variables, parameters, connections,
    and ontology mappings do not affect identity. Connection endpoint order,
    tensor axes, equation order and authored text are retained.
    """
    return _project(vars(model))


def _project(model: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": SEMANTIC_MODEL_SCHEMA,
        "model_name": model["model_name"],
        "version": model["version"],
        "annotation": model["annotation"],
        "variables": sorted(
            (
                _node(
                    node,
                    "name",
                    "var_type",
                    "data_type",
                    "dimensions",
                    "description",
                    "constraints",
                )
                for node in model["variables"]
            ),
            key=_encode,
        ),
        "connections": sorted(
            (
                _node(
                    node,
                    "source_variables",
                    "target_variables",
                    "connection_type",
                    "weight",
                    "annotation",
                    "description",
                )
                for node in model["connections"]
            ),
            key=_encode,
        ),
        "parameters": sorted(
            (
                _node(node, "name", "value", "type_hint", "description", "section")
                for node in model["parameters"]
            ),
            key=_encode,
        ),
        "equations": [
            _node(node, "label", "content", "format", "description")
            for node in model["equations"]
        ],
        "time_specification": _node(
            model["time_specification"],
            "time_type",
            "discretization",
            "horizon",
            "step_size",
        )
        if model["time_specification"] is not None
        else None,
        "ontology_mappings": sorted(
            (
                _node(node, "variable_name", "ontology_term", "description")
                for node in model["ontology_mappings"]
            ),
            key=_encode,
        ),
        "extensions": _value(model["extensions"]),
        "raw_sections": _value(model["raw_sections"]),
    }


def semantic_digest(model: GNNInternalRepresentation) -> str:
    """Return SHA-256 over the canonical semantic projection."""
    return hashlib.sha256(_encode(semantic_projection(model))).hexdigest()


def parsed_payload_semantic_digest(payload: Mapping[str, Any]) -> str:
    """Compute the v1 projection digest from a complete Step 3 model payload.

    Use the existing Step 3 handoff reader for artifact and run admission.
    """
    return hashlib.sha256(_encode(_project(payload))).hexdigest()


def compare_semantics(
    original: GNNInternalRepresentation, restored: GNNInternalRepresentation
) -> tuple[str, str, list[str]]:
    """Return both projection digests and the changed top-level model fields."""
    left, right = semantic_projection(original), semantic_projection(restored)
    changed = [field for field in left if _encode(left[field]) != _encode(right[field])]
    return (
        hashlib.sha256(_encode(left)).hexdigest(),
        hashlib.sha256(_encode(right)).hexdigest(),
        changed,
    )
