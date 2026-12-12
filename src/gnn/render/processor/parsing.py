#!/usr/bin/env python3
"""Parsing and normalization helpers for the GNN render processor.

Output-stem sanitization, typed-node/spec mapping adaptation, file-backed
parse-summary rehydration, initial-vector flattening, POMDP render
validation, and probability-matrix normalization shared by the render
pipeline.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, cast

from gnn.render.naming import safe_output_stem

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    np = cast(Any, None)
    NUMPY_AVAILABLE = False


def _safe_output_stem(value: Any, fallback: str = "model") -> str:
    """Sanitize a value into a filesystem-safe output stem (see render.naming)."""
    return safe_output_stem(value, fallback)


def _node_to_mapping(node: Any) -> Dict[str, Any]:
    """Convert one typed GNN node to the mapping renderers consume."""
    if isinstance(node, dict):
        return dict(node)
    to_dict = getattr(node, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        if isinstance(value, dict):
            return value
    return {
        key: getattr(node, key)
        for key in ("name", "value", "id", "dimensions", "type", "description")
        if hasattr(node, key)
    }


def _internal_representation_to_mapping(gnn_spec: Any) -> Dict[str, Any]:
    """Adapt ``GNNInternalRepresentation`` without leaking typed nodes.

    Framework renderers use a serialisable mapping contract. Passing the
    representation's ``Variable``/``Parameter`` instances through directly
    previously caused JAX to call ``.get`` on those objects and silently emit
    a degraded fallback. Keep the public object input accepted, but lower it to
    the same concrete matrix contract as dictionary callers.
    """
    parameter_nodes = [_node_to_mapping(item) for item in gnn_spec.parameters]
    serialized = gnn_spec.to_dict()
    parameter_values = {
        str(item["name"]): item.get("value")
        for item in parameter_nodes
        if item.get("name")
    }
    model_parameters = {
        key: value
        for key, value in parameter_values.items()
        if key.startswith("num_")
        or key
        in {
            "execution_contract",
            "b_tensor_order",
            "terminal_locations",
            "policy_horizon",
            "timescale_ratio",
            "timescale_ratio_1_0",
            "timescale_ratio_2_1",
            "seed",
            "random_seed",
            "action_precision",
            "inference_iterations",
            "passive_model",
        }
    }
    # A two-dimensional transition matrix has no control axis. Match the
    # file extractor's passive adapter, recording any synthetic preferences.
    adapter_notes: List[str] = []
    matrix_provenance: Dict[str, Any] = {}
    if NUMPY_AVAILABLE and "B" in parameter_values:
        if np.asarray(parameter_values["B"]).ndim == 2:
            model_parameters.setdefault("passive_model", True)
            if model_parameters["passive_model"] and "C" not in parameter_values:
                likelihood = np.asarray(parameter_values.get("A"))
                if likelihood.ndim == 2 and likelihood.shape[0] > 0:
                    parameter_values["C"] = [0.0] * likelihood.shape[0]
                    adapter_notes.append("passive_model_zero_preferences")
                    matrix_provenance["C"] = {
                        "source": "passive_model_adapter",
                        "shape": [likelihood.shape[0]],
                        "derived": True,
                        "reason": "zero preferences for passive HMM/Markov model",
                    }
    return {
        "name": gnn_spec.model_name or "model",
        "model_name": gnn_spec.model_name or "model",
        "variables": [_node_to_mapping(item) for item in gnn_spec.variables],
        "connections": serialized["connections"],
        "parameters": parameter_nodes,
        "model_parameters": model_parameters,
        "initialparameterization": parameter_values,
        "time_specification": serialized.get("time_specification"),
        "equations": serialized.get("equations", []),
        "adapter_notes": adapter_notes,
        "matrix_provenance": matrix_provenance,
    }


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Do not let JSON silently replace a duplicated domain, axis or table."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in TimedCategorical")
    return result


def timed_declarations(model: dict[str, Any]) -> str:
    """Produce the GNN variable and edge projection of a timed model."""

    def symbol(axis: dict[str, Any]) -> str:
        return str(axis["name"]) + ("_next" if axis["offset"] else "")

    domains = model["domains"]
    variables = {**domains, **{k + "_next": domains[k] for k in model["state_order"]}}
    if len(variables) != len(domains) + len(model["state_order"]) or not all(
        re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", name) for name in variables
    ):
        raise ValueError("Use distinct GNN identifiers including the _next suffix")
    lines = [f"{k}[{v},type=int]" for k, v in sorted(variables.items())]
    edges: list[str] = []
    for table in model["tables"].values():
        child, *parents = table["axes"]
        edges.extend(f"{symbol(axis)}>{symbol(child)}" for axis in parents)
    return (
        "## StateSpaceBlock\n\n"
        + "\n".join(lines)
        + "\n\n## Connections\n\n"
        + "\n".join(sorted(edges))
        + "\n\n"
    )


def read_timed_spec(source: Path) -> dict[str, Any] | None:
    """Admit the timed profile only when its GNN projection and source agree."""
    if source.suffix.lower() != ".md":
        return None
    body = source.read_text(encoding="utf-8-sig")
    if "TimedCategorical" not in body:
        return None
    headings = list(re.finditer(r"(?m)^[ \t]*#{1,6}[ \t]+([^\n]+)", body))
    labels = [match[1].strip() for match in headings]
    if "TimedCategorical" not in labels:
        return None
    required = {
        "GNNVersionAndFlags",
        "GNNSection",
        "ModelName",
        "StateSpaceBlock",
        "Connections",
        "TimedCategorical",
    }
    if (
        body[: headings[0].start()].strip()
        or set(labels) - {"ModelAnnotation"} != required
        or len(set(labels)) != len(labels)
        or any(not match[0].startswith("## ") for match in headings)
    ):
        raise ValueError("TimedCategorical requires one standalone GNN v1 model")
    sections = {}
    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        sections[labels[i]] = body[match.end() : end].strip()
    if (
        sections["GNNSection"] != "ActInfPOMDP"
        or sections["GNNVersionAndFlags"] != "GNN v1"
        or not sections["ModelName"]
        or "\n" in sections["ModelName"]
    ):
        raise ValueError("Expected a named GNN v1 ActInfPOMDP")
    model = json.loads(sections["TimedCategorical"], object_pairs_hook=_unique_keys)
    if not isinstance(model, dict):
        raise ValueError("Expected an object in TimedCategorical")
    try:
        projection = timed_declarations(model)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid TimedCategorical axes or domains: {exc}") from exc

    def records(value: str) -> list[str]:
        return sorted(line.strip() for line in value.splitlines() if line.strip())

    variables, edges = projection.removeprefix("## StateSpaceBlock").split(
        "## Connections"
    )
    if records(sections["StateSpaceBlock"]) != records(variables) or records(
        sections["Connections"]
    ) != records(edges):
        raise ValueError("GNN declarations disagree with the timed projection")
    return {"model_name": source.stem, "timed_categorical": model}


def _rehydrate_file_backed_parse_summary(
    gnn_spec: Dict[str, Any],
    *,
    native_agents: bool = False,
    preserve_discrete_structure: bool = False,
) -> Dict[str, Any]:
    """Turn the lightweight public parser summary back into a renderable spec.

    ``gnn.parse_gnn_file`` intentionally returns discovery metadata, including
    ``file_path`` and string variable names. The standalone renderer CLI used
    that summary as if it contained matrices; JAX then reported success after
    emitting a degraded fallback. When this exact summary shape is supplied, parse
    its source through the maintained POMDP extractor and use the canonical
    renderer mapping. Other dictionary contracts pass through unchanged.
    """
    if not (
        gnn_spec.get("success") is True
        and isinstance(gnn_spec.get("file_path"), str)
        and isinstance(gnn_spec.get("sections"), list)
    ):
        return gnn_spec

    source_path = Path(gnn_spec["file_path"])
    if not source_path.is_file():
        raise ValueError(f"Parsed GNN source file does not exist: {source_path}")

    from gnn.extract.pomdp_extractor import extract_pomdp_from_file
    from gnn.render.pomdp_processor import pomdp_to_gnn_spec

    timed = read_timed_spec(source_path)
    if timed is not None:
        return timed
    pomdp_space = extract_pomdp_from_file(source_path, strict_validation=True)
    if pomdp_space is None:
        raise ValueError(
            f"Parsed GNN source is not a renderable POMDP specification: {source_path}"
        )
    return pomdp_to_gnn_spec(
        pomdp_space,
        native_agents=native_agents,
        preserve_discrete_structure=preserve_discrete_structure,
        simulation_params=(pomdp_space.model_parameters or {}).get(
            "simulation_params", {}
        )
        if preserve_discrete_structure
        else {},
    )


def _normalize_initial_vectors(gnn_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten singleton-row/column C/D/E vectors before dimension inference.

    The structured Markdown parser preserves braces around a tuple as a
    one-row vector. Canonical inference must count its entries, not that row.
    Genuine multidimensional arrays remain intact for normal validation.
    """
    initial = gnn_spec.get("initialparameterization") or gnn_spec.get(
        "initial_parameterization"
    )
    if not isinstance(initial, dict):
        return gnn_spec
    normalized = dict(initial)
    for name in ("C", "D", "E"):
        if name in normalized:
            vector = np.asarray(normalized[name])
            if vector.ndim == 2 and 1 in vector.shape:
                normalized[name] = vector.reshape(-1).tolist()
    return {**gnn_spec, "initialparameterization": normalized}


def _render_succeeded(
    *,
    success_count: int,
    total_files: int,
    total_framework_successes: int,
    total_framework_attempts: int,
    strict_framework_success: bool = False,
) -> bool | int:
    """Evaluate render success while preserving partial success for normal pipelines."""
    if total_files == 0:
        return 2
    if total_framework_attempts > 0:
        if strict_framework_success:
            return (
                success_count == total_files
                and total_framework_successes == total_framework_attempts
            )
        framework_success_rate = (
            total_framework_successes / total_framework_attempts
        ) * 100
        return framework_success_rate >= 80.0 or success_count > 0
    return success_count == total_files


def validate_pomdp_for_rendering(pomdp_space: Any) -> Tuple[bool, List[str]]:
    """
    Validate POMDP space for rendering requirements.

    Args:
        pomdp_space: Extracted POMDP space object

    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors: list[Any] = []

    # Check basic dimensions
    if not hasattr(pomdp_space, "num_states") or pomdp_space.num_states is None:
        errors.append("Missing number of states")
    elif isinstance(pomdp_space.num_states, list):
        if any(n <= 0 for n in pomdp_space.num_states):
            errors.append("Invalid state dimensions (must be positive)")
    elif pomdp_space.num_states <= 0:
        errors.append("Invalid number of states (must be positive)")

    if (
        not hasattr(pomdp_space, "num_observations")
        or pomdp_space.num_observations is None
    ):
        errors.append("Missing number of observations")

    if not hasattr(pomdp_space, "num_actions") or pomdp_space.num_actions is None:
        errors.append("Missing number of actions")

    return len(errors) == 0, errors
