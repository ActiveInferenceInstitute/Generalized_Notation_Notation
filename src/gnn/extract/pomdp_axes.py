"""Shared axis declarations for POMDP likelihoods and transitions.

The resolver changes no values and uses only the standard library, so
headless extraction and numerical consumers can use the same contract.
"""

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

# Use the same dimension vocabulary during inference and validation.
ACTION_COUNTS = ("num_actions", "num_controls", "n_actions")
OUTCOME_COUNTS = ("num_obs", "num_observations", "n_obs", "num_location_obs")
STATE_COUNTS = ("num_hidden_states", "num_states", "n_states", "num_locations")

ACTION_OBSERVATION_STATE = "action_observation_state"
CANONICAL = "next_state_previous_state_action"
ACTION_NEXT_PREVIOUS = "action_next_state_previous_state"
ACTION_PREVIOUS_NEXT = "action_previous_state_next_state"

_ALIASES = {
    CANONICAL: CANONICAL,
    "next_previous_action": CANONICAL,
    "next_prev_action": CANONICAL,
    "states_next_states_previous_actions": CANONICAL,
    ACTION_NEXT_PREVIOUS: ACTION_NEXT_PREVIOUS,
    "action_next_previous": ACTION_NEXT_PREVIOUS,
    "actions_next_previous": ACTION_NEXT_PREVIOUS,
    ACTION_PREVIOUS_NEXT: ACTION_PREVIOUS_NEXT,
    "action_previous_next": ACTION_PREVIOUS_NEXT,
    "actions_previous_next": ACTION_PREVIOUS_NEXT,
}

_AXES = {
    CANONICAL: ("next_state", "previous_state", "action"),
    ACTION_NEXT_PREVIOUS: ("action", "next_state", "previous_state"),
    ACTION_PREVIOUS_NEXT: ("action", "previous_state", "next_state"),
}

_PERMUTATIONS = {
    CANONICAL: (0, 1, 2),
    ACTION_NEXT_PREVIOUS: (1, 2, 0),
    ACTION_PREVIOUS_NEXT: (2, 1, 0),
}

_SLICE_ORDERS = {
    "rows_previous_columns_next": ACTION_PREVIOUS_NEXT,
    "rows_next_columns_previous": ACTION_NEXT_PREVIOUS,
}


def declared_a_order(parameters: Mapping[str, Any], *, section: str = "") -> str:
    """Read the bare A order, checking raw lines before duplicate keys collapse."""
    orders = {
        str(v).strip().lower()
        for k, v in parameters.items()
        if k.lower() == "a_tensor_order"
    }
    for line in section.splitlines():
        key, colon, value = line.partition("#")[0].partition(":")
        if colon and key.strip().lower() == "a_tensor_order":
            orders.add(value.strip().lower())
    if not orders:
        return ""
    if len(orders) > 1:
        raise ValueError(f"conflicting a_tensor_order declarations {sorted(orders)}")
    order = next(iter(orders))
    if order != ACTION_OBSERVATION_STATE:
        raise ValueError(
            f"unsupported a_tensor_order {order!r}, expected {ACTION_OBSERVATION_STATE}"
        )
    return ACTION_OBSERVATION_STATE


def parse_b_order(raw: object) -> str:
    """Resolve a string alias or a provenance axis sequence."""
    if isinstance(raw, (list, tuple)):
        raw = "_".join(str(axis) for axis in raw)
    value = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if value and value not in _ALIASES:
        raise ValueError(f"Unsupported declared B tensor order: {value}")
    return _ALIASES.get(value, "")


def declared_b_order(parameters: Mapping[str, Any], *, name: str = "B") -> str:
    """Return the declared order, allowing a specific B family member first."""
    aliases = ("b_tensor_order", "B_tensor_order", "transition_tensor_order")
    suffix = name[1:]
    if suffix:
        for key in aliases:
            value = parameters.get(key + suffix)
            if value is not None and value != "":
                return parse_b_order(value)
    for key in aliases:
        value = parameters.get(key)
        if value is not None and value != "":
            return parse_b_order(value)
    return ""


def b_axes(order: str) -> tuple[str, str, str]:
    return _AXES[order]


def b_permutation(order: str) -> tuple[int, int, int]:
    """Index the stored axes in canonical (next, previous, action) order."""
    return _PERMUTATIONS[order]


def stored_b_order(declared: str, provenance: Mapping[str, Any]) -> str:
    """Use canonical custody markers before interpreting raw declarations."""
    if provenance.get("source_order") and (
        provenance.get("canonical_order") == CANONICAL
        or provenance.get("stored_order") == CANONICAL
    ):
        return CANONICAL
    if provenance.get("stored_order"):
        return parse_b_order(provenance["stored_order"])
    if declared:
        return declared
    if provenance.get("declared_order_explicit"):
        return parse_b_order(provenance.get("declared_order"))
    claimed = provenance.get("claimed_slice_convention")
    return parse_b_order(provenance.get("detected_order")) or (
        _SLICE_ORDERS.get(claimed, "") if isinstance(claimed, str) else ""
    )


def b_shape_orders(
    shape: Sequence[int], *, states: int | None = None, actions: int | None = None
) -> list[str]:
    """Layouts compatible with the complete shape and available dimensions."""
    if len(shape) != 3 or not all(shape):
        return []
    orders = []
    for order, (next_axis, previous_axis, action_axis) in _PERMUTATIONS.items():
        n, p, a = shape[next_axis], shape[previous_axis], shape[action_axis]
        if (
            n == p
            and (states is None or n == states)
            and (actions is None or a in (1, actions))
        ):
            orders.append(order)
    return orders


#: Shared probability-mass tolerance for the extract-side checks
#: (``pomdp_stochastic`` and ``stochastic_b_orders``). The type checker's
#: ``STOCHASTICITY_TOLERANCE`` has the same value (pinned by a test).
DEFAULT_ATOL = 1e-6


def _at(value: Any, index: tuple[int, ...]) -> float:
    for position in index:
        value = value[position]
    return float(value)


def worst_axis_sum(
    value: Any, shape: Sequence[int], axis: int, atol: float = DEFAULT_ATOL
) -> tuple[tuple[int, ...], float] | None:
    """First conditioning index whose sum over ``axis`` is not 1 within ``atol``.

    Returns ``(index_of_other_axes, total)`` for the first failing fibre, or
    ``None`` when every fibre sums to 1. A NaN total counts as failing.
    """
    others = [range(size) for position, size in enumerate(shape) if position != axis]
    for rest in product(*others):
        total = 0.0
        for k in range(shape[axis]):
            index = rest[:axis] + (k,) + rest[axis:]
            total += _at(value, index)
        if not abs(total - 1.0) <= atol:
            return tuple(rest), total
    return None


def stochastic_b_orders(
    value: Any,
    shape: Sequence[int],
    orders: Sequence[str],
    *,
    atol: float = DEFAULT_ATOL,
) -> list[str]:
    """Return candidate orders with unit mass over their next-state axis."""
    return [
        order
        for order in orders
        if worst_axis_sum(value, shape, b_permutation(order)[0], atol) is None
    ]


def resolve_b_order(
    value: Any,
    shape: Sequence[int],
    *,
    declared: str = "",
    provenance: Mapping[str, Any] | None = None,
    states: int | None = None,
    actions: int | None = None,
    default: str = ACTION_PREVIOUS_NEXT,
) -> str:
    """Choose an explicit order, stochastic evidence, or the established default."""
    metadata = provenance or {}
    order = stored_b_order(declared, metadata)
    bound = (
        declared
        or metadata.get("stored_order")
        or (
            metadata.get("source_order")
            and metadata.get("canonical_order") == CANONICAL
        )
    )
    if order and bound:
        if order not in b_shape_orders(shape, states=states):
            raise ValueError(f"B tensor shape {tuple(shape)} does not match {order}")
        action_count = shape[b_permutation(order)[2]]
        if actions is not None and action_count not in (1, actions):
            raise ValueError(
                f"Canonical B action dimension {action_count} does not match {actions}"
            )
        return order
    candidates = b_shape_orders(shape, states=states, actions=actions)
    if not candidates:
        raise ValueError(f"B tensor shape {tuple(shape)} has no supported axis order")
    stochastic = stochastic_b_orders(value, shape, candidates)
    possible = stochastic or candidates
    if order in possible:
        return order
    return default if default in possible else possible[0]
