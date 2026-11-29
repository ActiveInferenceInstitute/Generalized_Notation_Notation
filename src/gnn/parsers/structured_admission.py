"""Admission checks for the opt-in canonical JSON and YAML model readers."""

import math
from collections.abc import Iterable
from typing import Any

from .common import ConnectionType, DataType, VariableType

_LIST_FIELDS = {
    "variables": ("name",),
    "connections": ("source_variables", "target_variables"),
    "parameters": ("name", "value"),
    "equations": ("content",),
    "ontology_mappings": ("variable_name", "ontology_term"),
}
_DICT_FIELDS = ("extensions", "raw_sections")
_ROOT_FIELDS = {
    *_LIST_FIELDS,
    *_DICT_FIELDS,
    "model_name",
    "version",
    "annotation",
    "checksum",
    "created_at",
    "modified_at",
    "time_specification",
}
_ENUM_FIELDS: dict[str, dict[str, type]] = {
    "variables": {
        "type": VariableType,
        "var_type": VariableType,
        "data_type": DataType,
    },
    "connections": {"connection_type": ConnectionType},
}


def unique_string_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """Reject mapping keys a standard loader would silently overwrite or coerce."""
    mapping: dict[str, Any] = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("Structured model mappings require string keys")
        if key in mapping:
            raise ValueError(f"Duplicate structured model key: {key}")
        mapping[key] = value
    return mapping


def _check_value(value: Any, path: str, ancestors: set[int]) -> None:
    """Check the scalar domain shared by JSON and YAML without rewriting values."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        return
    if not isinstance(value, (dict, list)):
        raise ValueError(f"{path} must be a JSON-compatible value")
    if id(value) in ancestors:
        raise ValueError(f"{path} contains a cyclic value")
    ancestors.add(id(value))
    children = value.items() if isinstance(value, dict) else enumerate(value)
    for key, child in children:
        _check_value(child, f"{path}[{key!r}]", ancestors)
    ancestors.remove(id(value))


def _check_entries(
    model: dict[str, Any], field: str, required: tuple[str, ...], *, yaml: bool
) -> None:
    entries = model.get(field, [])
    if not isinstance(entries, list):
        raise ValueError(f"{field} must be a list")
    names: set[str] = set()
    for index, row in enumerate(entries):
        path = f"{field}[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{path} must be a mapping")
        for key in required:
            if key not in row:
                raise ValueError(f"{path}.{key} is required")
        for key, enum in _ENUM_FIELDS.get(field, {}).items():
            if key in row:
                try:
                    enum(row[key])
                except ValueError as exc:
                    raise ValueError(f"{path}.{key} has an unknown value") from exc
        if field == "variables" and "type" in row:
            if not yaml:
                raise ValueError(f"{path}.type must be declared as var_type in JSON")
            if "var_type" in row:
                raise ValueError(f"{path} has both type and var_type")
        if field == "variables" and "dimensions" in row:
            dimensions = row["dimensions"]
            if not isinstance(dimensions, list) or any(
                type(size) is not int for size in dimensions
            ):
                raise ValueError(f"{path}.dimensions must be a list of integers")
        if field == "connections":
            for key in required:
                names_at_endpoint = row[key]
                if not isinstance(names_at_endpoint, list) or any(
                    not isinstance(name, str) for name in names_at_endpoint
                ):
                    raise ValueError(f"{path}.{key} must be a list of strings")
        if field in {"equations", "ontology_mappings"}:
            for key in required:
                if not isinstance(row[key], str):
                    raise ValueError(f"{path}.{key} must be a string")
        if "name" in required:
            name = row["name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{path}.name must be a nonempty string")
            if name in names:
                raise ValueError(f"{path}.name duplicates {name!r}")
            names.add(name)


def validate_document(model: Any, *, yaml: bool = False) -> None:
    """Reject ambiguous or noncanonical input before permissive recovery."""
    if not isinstance(model, dict):
        raise ValueError("Structured model must be a mapping")
    if unknown := model.keys() - _ROOT_FIELDS:
        raise ValueError(
            f"Unknown structured model fields: {', '.join(sorted(unknown))}"
        )
    name = model.get("model_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("model_name must be a nonempty string")
    for field in ("version", "annotation"):
        if field in model and not isinstance(model[field], str):
            raise ValueError(f"{field} must be a string")
    for field in _DICT_FIELDS:
        if field in model and not isinstance(model[field], dict):
            raise ValueError(f"{field} must be a mapping")
    if model.get("time_specification") is not None and not isinstance(
        model["time_specification"], dict
    ):
        raise ValueError("time_specification must be a mapping or null")
    for field, required in _LIST_FIELDS.items():
        _check_entries(model, field, required, yaml=yaml)
    _check_value(model, "model", set())
