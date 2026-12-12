#!/usr/bin/env python3
"""Describe the as-written A and B axes without moving any tensor entries.

Likelihoods use an explicit action order. Transition orientation can also use
the existing comment and stochasticity evidence. Only the standard library is
required at import time.
"""

import re
from typing import Any, Dict, List, Optional

from .pomdp_axes import (
    ACTION_NEXT_PREVIOUS,
    ACTION_PREVIOUS_NEXT,
    b_axes,
    b_shape_orders,
    declared_a_order,
    declared_b_order,
    stochastic_b_orders,
)
from .pomdp_state import CANONICAL_B_ORDER
from .pomdp_support import POMDPExtractorSupportMixin


class POMDPOrientationMixin(POMDPExtractorSupportMixin):
    """Build source-order provenance for discrete likelihoods and transitions."""

    @staticmethod
    def _analyze_a_orientation(
        parameters: Dict[str, Any],
        section: str,
        shapes: Dict[str, tuple[int, ...]],
        actual: list[int],
    ) -> Dict[str, Any]:
        """Keep the declared likelihood roles even when all extents coincide."""
        try:
            order = declared_a_order(parameters, section=section)
        except ValueError as error:
            return {"contradiction": True, "reason": str(error)}
        if not order:
            return {}
        metadata: Dict[str, Any] = {
            "declared_order": order.split("_"),
            "declared_order_explicit": True,
            "stored_order": order,
            "observation_axis": 1,
        }
        if "A" in shapes:
            metadata["declared_shape"] = list(shapes["A"])
        # ModelParameters or B can supply the resolved counts. Neither can
        # silently override a contradictory StateSpaceBlock variable.
        if len(actual) == 3:
            widths = {name.lower(): dims[0] for name, dims in shapes.items()}
            expected = [widths.get(k, n) for k, n in zip(("u", "o", "s"), actual)]
            if expected != actual:
                metadata.update(
                    contradiction=True,
                    reason=f"shape {actual} disagrees with StateSpaceBlock [u, o, s] {expected}",
                )
        return metadata

    # --- B-orientation metadata (detection only; never re-orients data) ---

    _AXIS_ALIASES = {
        "next_state": "next_state",
        "next": "next_state",
        "s_next": "next_state",
        "states_next": "next_state",
        "s'": "next_state",
        "previous_state": "previous_state",
        "prev_state": "previous_state",
        "previous": "previous_state",
        "prev": "previous_state",
        "s_prev": "previous_state",
        "states_previous": "previous_state",
        "action": "action",
        "actions": "action",
        "u": "action",
    }

    def _parse_declared_b_order(self, state_space_block: str) -> Optional[List[str]]:
        """Parse the declared B axis order from the StateSpaceBlock comment."""
        for line in state_space_block.split("\n"):
            if "B[" not in line:
                continue
            for match in re.finditer(r"B\[([^\]]+)\]", line):
                axes = [part.strip().lower() for part in match.group(1).split(",")]
                order: List[str] = []
                for axis in axes:
                    for alias, canonical in self._AXIS_ALIASES.items():
                        if axis == alias or axis.startswith(alias):
                            if canonical not in order:
                                order.append(canonical)
                            break
                if len(order) == 3:
                    return order
        return None

    def _parse_claimed_slice_convention(self, parameterization: str) -> Optional[str]:
        """Parse the claimed per-slice convention from the InitialParameterization B comment."""
        near_b = re.search(
            r"#\s*B:.*?(?=\n(?:[A-Za-zπ_]\w*\s*=)|$)",
            parameterization,
            re.DOTALL,
        )
        text = near_b.group(0).lower() if near_b else parameterization.lower()
        if ("rows are previous" in text or "rows as previous" in text) and (
            "columns are next" in text or "columns as next" in text
        ):
            return "rows_previous_columns_next"
        if "rows are next" in text or "rows as next" in text:
            return "rows_next_columns_previous"
        return None

    def _detect_b_order(self, b_matrix: Any) -> Optional[List[str]]:
        """Report a detected order only when its shape and mass are decisive."""
        shape = self._nested_shape(b_matrix)
        try:
            orders = stochastic_b_orders(b_matrix, shape, b_shape_orders(shape))
        except (IndexError, TypeError, ValueError, OverflowError):
            return None
        return list(b_axes(orders[0])) if len(orders) == 1 else None

    def _analyze_b_orientation(
        self,
        state_space_block: str,
        parameterization: str,
        b_matrix: Any,
        model_parameters: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Produce B-orientation metadata for matrix_provenance['B']."""
        reason: Optional[str] = None
        try:
            stored_declaration = declared_b_order(model_parameters)
        except ValueError as error:
            reason = str(error)
            stored_declaration = ""
        declared = (
            list(b_axes(stored_declaration))
            if stored_declaration
            else self._parse_declared_b_order(state_space_block)
        )
        claimed = self._parse_claimed_slice_convention(parameterization)
        detected = self._detect_b_order(b_matrix)

        # Contradiction requires decisive data (doubly-stochastic/ambiguous
        # data is NEVER a contradiction by itself): the detected orientation
        # must disagree with the declared axis order (or, absent a declaration,
        # with the claimed convention / canonical order).
        if reason is None and detected is not None:
            reference = declared
            reference_label = "declared"
            if reference is None:
                reference = (
                    list(CANONICAL_B_ORDER)
                    if claimed is None
                    else (
                        list(b_axes(ACTION_PREVIOUS_NEXT))
                        if claimed == "rows_previous_columns_next"
                        else list(b_axes(ACTION_NEXT_PREVIOUS))
                    )
                )
                reference_label = "claimed" if claimed else "canonical"
            if detected != reference:
                reason = (
                    f"detected B orientation {detected} contradicts the "
                    f"{reference_label} order {reference}"
                )

        return {
            "declared_order": declared or list(CANONICAL_B_ORDER),
            "declared_order_explicit": declared is not None,
            "claimed_slice_convention": claimed,
            "detected_order": detected,
            "canonical_order": list(CANONICAL_B_ORDER),
            "contradiction": reason is not None,
            "reason": reason,
        }
