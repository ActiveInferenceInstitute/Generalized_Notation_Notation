#!/usr/bin/env python3
"""
Strict probability and dimension diagnostics for extracted discrete POMDPs.

``stochastic_diagnostics`` inspects the as-written Active Inference tensors of
a discrete :class:`~gnn.extract.pomdp_state.POMDPStateSpace` and returns one
:class:`StochasticDiagnostic` per violated contract. It never re-orients,
normalizes or otherwise mutates the payload; :class:`POMDPExtractor` decides
whether a diagnostic is raised, collected or only logged.

Contracts (``atol`` defaults to ``1e-6``):

- ``A`` / ``A_*`` likelihoods: every entry is finite and non-negative, and the
  sum over observations is ``1`` for every conditioning index. This is axis 1
  for an explicit ``A[action, observation, state]`` and axis 0 otherwise.
- ``B`` transitions: finite non-negative entries; the sum over the declared
  next-state axis is ``1`` for every (previous state, action) pair. Without a
  machine-readable order, any compatible supported layout with unit mass is
  admitted. Unspecified higher-rank factored transitions retain their
  square-state-axis diagnostic.
- ``D`` / ``D_*`` priors: finite non-negative probability vectors summing to
  ``1``. ``D`` additionally matches ``num_states``.
- ``C`` / ``C_*`` preferences: finite entries (log-preferences may be
  negative). ``C`` additionally matches ``num_observations`` on its leading
  axis.

Dimension violations use ``GNN-E002`` (shape contradiction); probability
violations use ``GNN-E007`` (non-stochastic, negative or non-finite tensor).

This module is stdlib-only at import time.
"""

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .pomdp_axes import (
    ACTION_COUNTS,
    ACTION_OBSERVATION_STATE,
    DEFAULT_ATOL,
    OUTCOME_COUNTS,
    STATE_COUNTS,
    b_permutation,
    b_shape_orders,
    declared_a_order,
    declared_b_order,
    parse_b_order,
)
from .pomdp_axes import worst_axis_sum as _worst_axis_sum
from .pomdp_state import POMDPStateSpace, _shape_of

DIMENSION_CODE = "GNN-E002"
PROBABILITY_CODE = "GNN-E007"
_A_COUNT_AXIS = {
    name: axis
    for axis, names in enumerate((ACTION_COUNTS, OUTCOME_COUNTS, STATE_COUNTS))
    for name in names
}
_PHASE_TRANSITION = re.compile(r"^B_(?:t|regime)(?:\d*|_\w+)$", re.IGNORECASE)

__all__ = [
    "DEFAULT_ATOL",
    "DIMENSION_CODE",
    "PROBABILITY_CODE",
    "StochasticDiagnostic",
    "action_likelihood_diagnostics",
    "stochastic_diagnostics",
]


@dataclass(frozen=True)
class StochasticDiagnostic:
    """One violated probability or dimension contract."""

    code: str
    tensor: str
    message: str


def _family(key: str) -> Optional[str]:
    """Return 'A'/'B'/'C'/'D' for ``X`` or ``X_<suffix>`` keys, else None."""
    for prefix in ("A", "B", "C", "D"):
        if key == prefix or key.startswith(f"{prefix}_"):
            return prefix
    return None


def _flatten(value: Any) -> Iterator[Any]:
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)
    else:
        yield value


def _entry_fault(value: Any) -> Optional[str]:
    """Describe the first non-numeric, non-finite or ragged entry fault."""
    for entry in _flatten(value):
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            return f"non-numeric entry {entry!r}"
        try:
            finite = math.isfinite(float(entry))
        except OverflowError:
            finite = False
        if not finite:
            return f"non-finite entry {entry!r}"
    return None


def _negative_entry(value: Any) -> Optional[float]:
    for entry in _flatten(value):
        if float(entry) < 0.0:
            return float(entry)
    return None


def _is_rectangular(value: Any, shape: Sequence[int]) -> bool:
    """True when every nesting level matches the inferred shape."""
    if not shape:
        return not isinstance(value, (list, tuple))
    if not isinstance(value, (list, tuple)) or len(value) != shape[0]:
        return False
    return all(_is_rectangular(item, shape[1:]) for item in value)


def _b_next_axes(key: str, shape: Sequence[int], space: POMDPStateSpace) -> List[int]:
    """Candidate next-state axes for a transition tensor."""
    if len(shape) < 3 or (key == "B" and len(shape) != 3):
        return [0]
    phase_offset = 1 if len(shape) == 4 and _PHASE_TRANSITION.fullmatch(key) else 0
    if len(shape) == 3 or phase_offset:
        provenance = (space.matrix_provenance or {}).get(key) or {}
        order = (
            parse_b_order(provenance.get("stored_order"))
            or declared_b_order(space.model_parameters or {}, name=key)
            or parse_b_order(provenance.get("detected_order"))
        )
        candidates = b_shape_orders(shape[phase_offset:])
        if order:
            if order not in candidates:
                raise ValueError(f"tensor shape {list(shape)} does not match {order}")
            return [phase_offset + b_permutation(order)[0]]
        if candidates:
            return [phase_offset + b_permutation(order)[0] for order in candidates]
        if phase_offset:
            raise ValueError(
                f"phase tensor shape {list(shape)} has no supported layout"
            )
    paired = sorted(
        {
            axis
            for axis in range(len(shape))
            for other in range(len(shape))
            if axis != other and shape[axis] == shape[other]
        }
    )
    return paired or list(range(len(shape)))


def _check_tensor(
    key: str,
    family: str,
    value: Any,
    space: POMDPStateSpace,
    atol: float,
    *,
    section: str = "",
    action_only: bool = False,
) -> List[StochasticDiagnostic]:
    diagnostics: List[StochasticDiagnostic] = []

    def add(code: str, message: str) -> None:
        diagnostics.append(StochasticDiagnostic(code, key, f"{key}: {message}"))

    shape = _shape_of(value)
    action_order = ""
    if key == "A":
        provenance = (space.matrix_provenance or {}).get("A", {})
        if provenance.get("contradiction"):
            add(DIMENSION_CODE, provenance["reason"])
            return diagnostics
        try:
            action_order = declared_a_order(
                space.model_parameters or {}, section=section
            )
        except ValueError as error:
            add(DIMENSION_CODE, str(error))
            return diagnostics
        if not action_order:
            if len(shape) == 3 and (space.num_state_factors or 0) < 2:
                add(
                    DIMENSION_CODE,
                    f"rank-three A requires a_tensor_order: {ACTION_OBSERVATION_STATE} "
                    "in ModelParameters for an action-conditioned likelihood",
                )
                return diagnostics
            if action_only:
                return diagnostics

    if not isinstance(value, (list, tuple)):
        if key == family:
            add(DIMENSION_CODE, "expected a numeric tensor or vector")
        return diagnostics
    if not shape or 0 in shape or not _is_rectangular(value, shape):
        add(DIMENSION_CODE, f"ragged or empty tensor with inferred shape {shape}")
        return diagnostics

    fault = _entry_fault(value)
    if fault is not None:
        add(PROBABILITY_CODE, fault)
        return diagnostics

    if key == "C" and space.num_observations and shape[0] != space.num_observations:
        add(
            DIMENSION_CODE,
            f"length {shape[0]} does not match num_observations "
            f"{space.num_observations}",
        )
    if key == "D" and space.num_states and shape[0] != space.num_states:
        add(
            DIMENSION_CODE,
            f"length {shape[0]} does not match num_states {space.num_states}",
        )
    if family == "C":
        return diagnostics  # log-preferences: any finite real is admissible

    negative = _negative_entry(value)
    if negative is not None:
        add(PROBABILITY_CODE, f"negative probability entry {negative!r}")
        return diagnostics

    if family == "D":
        rows = [value] if len(shape) == 1 else list(value)
        for row_index, row in enumerate(rows):
            total = sum(float(entry) for entry in _flatten(row))
            if abs(total - 1.0) > atol:
                where = "" if len(shape) == 1 else f" row {row_index}"
                add(
                    PROBABILITY_CODE,
                    f"prior{where} sums to {total:.6g}, expected 1 (atol={atol:g})",
                )
                break
        return diagnostics

    if family == "A":
        if len(shape) < 2:
            add(
                DIMENSION_CODE,
                f"likelihood must have an observation and a state axis, got {shape}",
            )
            return diagnostics
        if action_order:
            expected = [space.num_actions, space.num_observations, space.num_states]
            declared = provenance.get("declared_shape")
            if declared and declared != shape:
                add(
                    DIMENSION_CODE,
                    f"shape {shape} does not match declared A shape {declared}",
                )
                return diagnostics
            # Check all aliases, including those masked by dimension
            # inference or another spelling in ModelParameters.
            for key_name, count in (space.model_parameters or {}).items():
                axis = _A_COUNT_AXIS.get(key_name.lower())
                if (
                    axis is not None
                    and len(shape) == 3
                    and (isinstance(count, bool) or count != shape[axis])
                ):
                    add(
                        DIMENSION_CODE,
                        f"shape {shape} disagrees with {key_name}={count!r} on axis {axis}",
                    )
                    return diagnostics
            if shape != expected:
                add(
                    DIMENSION_CODE,
                    f"shape {shape} does not match {action_order} {expected}",
                )
                return diagnostics
        axis = 1 if action_order else 0
        worst = _worst_axis_sum(value, shape, axis, atol)
        if worst is not None:
            index, total = worst
            column = (
                f"column [action={index[0]}, state={index[1]}]"
                if action_order
                else f"column {list(index)}"
            )
            add(
                PROBABILITY_CODE,
                f"{column} sums to {total:.6g} over the observation "
                f"axis, expected 1 (atol={atol:g})",
            )
        return diagnostics

    # family == "B"
    try:
        candidates = _b_next_axes(key, shape, space)
    except ValueError as error:
        add(DIMENSION_CODE, str(error))
        return diagnostics
    failures: Dict[int, Tuple[Tuple[int, ...], float]] = {}
    for axis in candidates:
        worst = _worst_axis_sum(value, shape, axis, atol)
        if worst is None:
            return diagnostics
        failures[axis] = worst
    axis = candidates[0]
    index, total = failures[axis]
    axes_text = (
        f"next-state axis {axis}"
        if len(candidates) == 1
        else f"any candidate next-state axis {candidates} (axis {axis} shown)"
    )
    message = (
        f"conditional {list(index)} sums to {total:.6g} over {axes_text}, "
        f"expected 1 (atol={atol:g})"
    )
    unsupported = [
        other
        for other in range(len(shape))
        if other not in candidates
        and _worst_axis_sum(value, shape, other, atol) is None
    ]
    if unsupported:
        message += (
            f"; axis {unsupported[0]} is stochastic, but that stored layout "
            "matches no supported next-state order"
        )
    add(PROBABILITY_CODE, message)
    return diagnostics


def action_likelihood_diagnostics(
    space: POMDPStateSpace, *, section: str = "", atol: float = DEFAULT_ATOL
) -> List[StochasticDiagnostic]:
    """Check only the action-conditioned A contract, including missing orders.

    Pass the raw ModelParameters body to detect contradictory repeated keys.
    Ordinary matrices and observation-leading factor slices are out of scope.
    """
    if space.model_kind != "discrete":
        return []
    value = (space.matrices or {}).get("A", space.A_matrix)
    if value is None:
        # Shape-only declarations have no conditionals. A failed literal
        # already carries a located GNN-E006 from the parameter parser.
        return []
    return _check_tensor(
        "A", "A", value, space, atol, section=section, action_only=True
    )


def stochastic_diagnostics(
    space: POMDPStateSpace, *, atol: float = DEFAULT_ATOL
) -> List[StochasticDiagnostic]:
    """Return every probability/dimension violation in a discrete payload.

    Continuous (linear-Gaussian) payloads carry no categorical tensors and
    always return an empty list. Keys are visited in payload order so the
    first diagnostic is deterministic.
    """
    if space.model_kind != "discrete":
        return []
    tensors: Dict[str, Any] = dict(space.matrices or {})
    for key, attribute in (
        ("A", space.A_matrix),
        ("B", space.B_matrix),
        ("C", space.C_vector),
        ("D", space.D_vector),
    ):
        if attribute is not None:
            tensors.setdefault(key, attribute)
    diagnostics: List[StochasticDiagnostic] = []
    for key, value in tensors.items():
        family = _family(key)
        if family is None:
            continue
        diagnostics.extend(_check_tensor(key, family, value, space, atol))
    return diagnostics
