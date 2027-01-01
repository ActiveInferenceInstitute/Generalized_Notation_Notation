"""Shared helpers for formal schema parsers (XSD, ASN.1, PKL, Alloy, Z)."""

import json
import re
from typing import Any, Dict, Optional, Union, cast

from ..common import TimeSpecification

__all__ = ["_extract_line_model_data", "_time_specification_from_mapping"]


def _extract_line_model_data(
    content: str, comment_prefix: str
) -> Optional[Dict[str, Any]]:
    """Read one native line comment without consuming later declarations.

    A present MODEL_DATA comment is an explicit interchange payload. Invalid
    JSON or a non-object payload must fail rather than silently admit a native
    declaration with a different identity.
    """
    prefix_pattern = r"%+" if comment_prefix == "%" else re.escape(comment_prefix)
    match = re.search(
        rf"{prefix_pattern}[ \t]*MODEL_DATA:[ \t]*([^\r\n]*)",
        content,
        re.MULTILINE,
    )
    if match is None:
        return None
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed MODEL_DATA line comment: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("MODEL_DATA line comment requires a JSON object")
    return data


def _time_specification_from_mapping(data: Dict[str, Any]) -> TimeSpecification:
    """Build a typed time specification from embedded schema data."""
    raw_step_size = data.get("step_size")
    step_size = float(raw_step_size) if raw_step_size is not None else None
    return TimeSpecification(
        time_type=str(data.get("time_type", data.get("type", "Static"))),
        discretization=(
            str(data["discretization"])
            if data.get("discretization") is not None
            else None
        ),
        horizon=cast(Optional[Union[int, str]], data.get("horizon")),
        step_size=step_size,
        metadata=data.get("metadata", {}),
    )
