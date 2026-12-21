#!/usr/bin/env python3
"""Canonical POMDP render contract shared by framework renderers.

This module defines the canonical POMDP specification types and the
``build_canonical_pomdp_spec()`` function that normalises GNN specs into
``canonical_pomdp_v1`` form with explicit ``A/B/C/D`` (and optional ``E``)
matrices and B stored as ``(next_state, previous_state, action)``.

TypedDict definitions (``CanonicalPomdpSpec``, ``InitialParameterization``,
``RxInferSimulationV1``) provide typed contracts for renderers and consumers.
The ``ModelKind`` enum and model-kind detection are re-exported from the
stdlib-only leaf ``gnn.extract.model_kinds``.
"""

from __future__ import annotations

import re
from copy import deepcopy
from numbers import Integral, Real
from typing import Any, Dict, Iterable, List, Tuple, TypedDict, cast

import numpy as np

from gnn.extract.model_kinds import (
    _NONSTATIONARY_SCHEDULE_KEYS,
    _REGIME_SWITCHED_MATRIX_KEY,
    _TIME_INDEXED_MATRIX_KEY,
    _is_active_inference_matrix_key,
)
from gnn.extract.model_kinds import MODEL_KIND_PRECEDENCE as _KIND_PRECEDENCE

# Model-kind detection lives in the stdlib-only leaf ``gnn.extract.model_kinds``;
# these names are re-exported so existing ``gnn.render.pomdp_contract`` imports
# resolve to the same objects.
from gnn.extract.model_kinds import ModelKind as ModelKind
from gnn.extract.model_kinds import (
    declares_thrml_coupled_agents as declares_thrml_coupled_agents,
)
from gnn.extract.model_kinds import detect_model_kind as detect_model_kind
from gnn.extract.model_kinds import detect_model_kinds as detect_model_kinds
from gnn.extract.model_kinds import (
    detect_pomdp_space_model_kind as detect_pomdp_space_model_kind,
)
from gnn.extract.model_kinds import (
    detect_pomdp_space_model_kinds as detect_pomdp_space_model_kinds,
)
from gnn.extract.model_kinds import (
    model_kinds_from_extraction as model_kinds_from_extraction,
)
from gnn.extract.pomdp_axes import CANONICAL as CANONICAL_B_ORDER
from gnn.extract.pomdp_axes import (
    b_permutation,
    b_shape_orders,
    declared_a_order,
    declared_b_order,
    resolve_b_order,
    stochastic_b_orders,
    stored_b_order,
)

# Only source decimal rounding drift may be corrected; arbitrary weights
# require the explicit demo adapter and never enter strict canonical models.
DECLARED_PROBABILITY_MASS_ATOL = 1e-4


class InitialParameterization(TypedDict, total=False):
    """The A/B/C/D/E matrices of a canonical POMDP."""

    A: List[List[float]]  # likelihood [obs, state]
    B: List[List[List[float]]]  # transition [next, prev, action]
    C: List[float]  # log-preferences over observations
    D: List[float]  # prior over initial states
    E: List[float]  # habit / policy prior over actions


class CanonicalPomdpSpec(TypedDict, total=False):
    """Output of ``build_canonical_pomdp_spec()`` — a normalised GNN spec."""

    model_name: str
    model_parameters: Dict[str, Any]
    initialparameterization: InitialParameterization
    initial_parameterization: InitialParameterization
    matrix_provenance: Dict[str, Any]
    structured_pomdp: Dict[str, Any]
    canonical_pomdp_schema: str


class RxInferSimulationV1(TypedDict, total=False):
    """The ``rxinfer_simulation_v1`` output schema from a rendered RxInfer script."""

    schema_version: str
    success: bool
    framework: str
    model_name: str
    num_timesteps: int
    observations: List[int]
    true_states: List[int]
    actions: List[int]
    beliefs: List[List[float]]
    expected_free_energy: List[float]
    expected_free_energy_convention: str
    efe_per_action: List[List[float]]
    variational_free_energy: List[float]  # per-iteration VFE trace
    vfe_per_iteration: List[float]  # alias for variational_free_energy
    policy_posterior: List[List[float]]
    model_parameters: Dict[str, Any]
    matrix_provenance: Dict[str, Any]
    runtime_metadata: Dict[str, Any]
    metrics: Dict[str, Any]
    validation: Dict[str, Any]


def nested_shape(value: Any) -> List[int]:
    """Return the shape of a regular nested list-like value."""
    shape: List[int] = []
    current = value
    while isinstance(current, (list, tuple)):
        shape.append(len(current))
        if not current:
            break
        current = current[0]
    return shape


def normalise_vector(
    value: Any, *, name: str, allow_weights: bool = False
) -> List[float]:
    """Return a finite probability vector."""
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(vector).all() or np.any(vector < 0):
        raise ValueError(f"{name} must contain finite nonnegative probabilities")
    total = float(vector.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"{name} must have positive finite mass")
    if not allow_weights and not np.isclose(
        total, 1.0, rtol=0, atol=DECLARED_PROBABILITY_MASS_ATOL
    ):
        raise ValueError(f"{name} probability mass must be one, got {total}")
    return cast(List[float], (vector / total).astype(float).tolist())


def normalise_matrix_columns(
    value: Any, *, name: str, allow_weights: bool = False
) -> List[List[float]]:
    """Return a 2-D matrix with columns summing to one."""
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {matrix.shape}")
    if min(matrix.shape) <= 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError(f"{name} must contain finite nonnegative probabilities")
    output = matrix.copy()
    for column in range(output.shape[1]):
        total = float(output[:, column].sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError(f"{name} column {column} has invalid probability mass")
        if not allow_weights and not np.isclose(
            total, 1.0, rtol=0, atol=DECLARED_PROBABILITY_MASS_ATOL
        ):
            raise ValueError(
                f"{name} column {column} probability mass must be one, got {total}"
            )
        output[:, column] /= total
    return cast(List[List[float]], output.astype(float).tolist())


def _declared_b_order(model_parameters: Dict[str, Any]) -> str:
    """Return the normalized stored orientation used by render callers."""
    return declared_b_order(model_parameters)


def numeric_array(value: Any, name: str) -> np.ndarray:
    """Accept numeric inputs without coercing authored booleans or strings."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
        return value
    raw = np.asarray(value, dtype=object)
    if any(
        isinstance(entry, (bool, np.bool_)) or not isinstance(entry, Real)
        for entry in raw.flat
    ):
        raise ValueError(f"{name} must contain numeric values")
    return np.asarray(raw, dtype=np.float64)


def _require_state_only_likelihood(model_parameters: Dict[str, Any]) -> None:
    """A two-axis renderer has no semantics for a controlled sensor."""
    if declared_a_order(model_parameters):
        raise ValueError(
            "unsupported-action-likelihood: this backend requires A[observation, state]. "
            "Use a backend supporting A[action, observation, state] or explicitly "
            "condition on a fixed action before conversion."
        )


def canonicalise_pymdp_likelihood_prior(
    initial: Dict[str, Any],
    model_parameters: Dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate categorical observation likelihood, preferences and state prior."""
    _require_state_only_likelihood(model_parameters)
    likelihood = np.asarray(
        normalise_matrix_columns(numeric_array(initial["A"], "A"), name="A")
    )
    observations, states = likelihood.shape
    for key, expected in (
        ("num_states", states),
        ("num_hidden_states", states),
        ("num_obs", observations),
        ("num_observations", observations),
    ):
        if key in model_parameters:
            declared = model_parameters[key]
            if (
                type(declared) is bool
                or not isinstance(declared, Integral)
                or declared != expected
            ):
                raise ValueError(f"A shape does not match declared {key}")
    preferences = numeric_array(initial["C"], "C").flatten()
    if len(preferences) != observations or not np.isfinite(preferences).all():
        raise ValueError(f"C must contain {observations} finite preferences")
    prior = np.asarray(normalise_vector(numeric_array(initial["D"], "D"), name="D"))
    if len(prior) != states:
        raise ValueError(f"D must contain {states} probabilities")
    return likelihood, preferences, prior


def pymdp_policy_horizon(parameters: Dict[str, Any]) -> int:
    """Return a positive integer policy horizon without coercion."""
    value = parameters.get("policy_len", 1)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("policy_len must be a positive integer")
    return int(value)


def canonicalise_pymdp_policy_prior(
    value: Any, *, num_actions: int, policy_len: int
) -> np.ndarray | None:
    """Validate a declared prior against the complete native policy space."""
    if value is None:
        return None
    prior = np.asarray(normalise_vector(numeric_array(value, "E"), name="E"))
    remaining = len(prior)
    declared_horizon = 0
    if num_actions > 1:
        while remaining > 1 and remaining % num_actions == 0:
            remaining //= num_actions
            declared_horizon += 1
    if remaining != 1 or (num_actions > 1 and declared_horizon != policy_len):
        raise ValueError(
            f"E length must match {num_actions} actions over a policy horizon of {policy_len}"
        )
    return prior


def canonicalise_b_matrix(
    value: Any,
    *,
    num_states: int,
    num_actions: int | None,
    model_parameters: Dict[str, Any],
    b_provenance: Dict[str, Any] | None = None,
    strict_types: bool = False,
) -> Tuple[List[List[List[float]]], Dict[str, Any]]:
    """Return B as ``(next_state, previous_state, action)``."""
    raw = (
        numeric_array(value, "B")
        if strict_types
        else np.asarray(value, dtype=np.float64)
    )
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("B must contain finite nonnegative probabilities")
    declared_order = _declared_b_order(model_parameters)
    if raw.ndim == 2:
        if raw.shape != (num_states, num_states):
            raise ValueError(
                f"B must be ({num_states}, {num_states}) for passive dynamics, got {raw.shape}"
            )
        tensor = raw[:, :, np.newaxis]
        source_order = "next_state_previous_state"
    elif raw.ndim == 3:
        source_order = resolve_b_order(
            raw,
            raw.shape,
            declared=declared_order,
            provenance=b_provenance,
            states=num_states,
            actions=num_actions,
        )
        tensor = raw.transpose(b_permutation(source_order))
    else:
        raise ValueError(f"B must be 2-D or 3-D, got shape {raw.shape}")

    if tensor.shape[0] != num_states or tensor.shape[1] != num_states:
        raise ValueError(
            f"Canonical B shape {tensor.shape} does not match {num_states} states"
        )
    if num_actions is not None and tensor.shape[2] not in {1, num_actions}:
        raise ValueError(
            f"Canonical B action dimension {tensor.shape[2]} does not match {num_actions}"
        )

    output = tensor.astype(np.float64).copy()
    for action in range(output.shape[2]):
        for previous_state in range(output.shape[1]):
            total = float(output[:, previous_state, action].sum())
            if not np.isfinite(total) or total <= 0.0:
                raise ValueError(
                    "B[:, previous_state, action] must have positive finite mass "
                    f"for previous_state={previous_state}, action={action}"
                )
            if not np.isclose(total, 1.0, rtol=0, atol=DECLARED_PROBABILITY_MASS_ATOL):
                raise ValueError(f"B probability mass must be one, got {total}")
            output[:, previous_state, action] /= total

    return (
        cast(List[List[List[float]]], output.astype(float).tolist()),
        {
            "source_order": source_order,
            "canonical_order": CANONICAL_B_ORDER,
            "shape": list(output.shape),
            "orientation_transformed": source_order != CANONICAL_B_ORDER,
            "normalized": bool(not np.array_equal(output, tensor)),
        },
    )


def canonicalise_factor_b(
    spec: Dict[str, Any],
    key: str,
    *,
    num_states: int,
    num_actions: int | None = None,
) -> np.ndarray:
    """Validate a retained transition and return a fresh [next, previous, action] tensor.

    The composed model's global order and action count describe the joint B.
    Its components retain their own source layouts and, for independent
    controls, their own action counts. A factor-specific declaration wins over
    recorded source order, which in turn precedes the global default.
    """
    structured = spec["structured_pomdp"]
    raw = structured["matrices"][key]
    metadata = (
        (spec.get("matrix_provenance") or {}).get(key)
        or (structured.get("matrix_provenance") or {}).get(key)
        or {}
    )
    params = dict(spec.get("model_parameters") or {})
    source = metadata.get("source_order")
    if np.ndim(raw) == 3 and source and source != "inferred":
        params["b_tensor_order"] = source
    order = declared_b_order(params, name=key)
    canonical, _ = canonicalise_b_matrix(
        raw,
        num_states=num_states,
        num_actions=num_actions,
        model_parameters={"b_tensor_order": order},
        b_provenance=metadata,
        strict_types=True,
    )
    tensor = np.asarray(canonical)
    if num_actions is not None and tensor.shape[2] != num_actions:
        raise ValueError(
            f"{key} must have {num_actions} actions, got {tensor.shape[2]}"
        )
    return tensor


def _first_int(*values: Any, required: bool = True) -> int:
    """Handle first int for internal callers."""
    for value in values:
        if value is None:
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    if required:
        raise ValueError("required positive integer dimension is missing")
    return 0


def _infer_num_actions_from_b(value: Any, *, num_states: int) -> int:
    """Infer the control dimension from a passive or controlled B matrix."""
    shape = nested_shape(value)
    if len(shape) == 2:
        return 1 if shape == [num_states, num_states] else 0
    if len(shape) != 3:
        return 0
    if shape[0] == num_states and shape[1] == num_states:
        return shape[2]
    if shape[1] == num_states and shape[2] == num_states:
        return shape[0]
    return 0


def _require_keys(mapping: Dict[str, Any], keys: Iterable[str]) -> None:
    """Handle require keys for internal callers."""
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"Missing required initialparameterization keys: {missing}")


def pymdp_nonstationary_transition(keys: Iterable[str]) -> str:
    """Identify the single time-varying transition family PyMDP executes."""
    phase_keys = sorted(
        {
            key
            for key in keys
            if _TIME_INDEXED_MATRIX_KEY.fullmatch(key)
            or _REGIME_SWITCHED_MATRIX_KEY.fullmatch(key)
        }
    )
    if len(phase_keys) != 1 or not phase_keys[0].lower().startswith("b_"):
        detail = ", ".join(phase_keys) or "no transition tensor"
        raise ValueError(
            "unsupported-nonstationary: PyMDP requires exactly one B_t or "
            f"B_regime tensor and supports no other time-varying matrices; found {detail}"
        )
    return phase_keys[0]


def pymdp_regime_schedule(
    key: str, parameters: Dict[str, Any], *, phases: int
) -> list[int] | None:
    """Validate the authored schedule, preserving every declared regime index."""
    declared = sorted(_NONSTATIONARY_SCHEDULE_KEYS.intersection(parameters))
    if "_regime" not in key.lower():
        if declared:
            raise ValueError(
                f"{key} uses consecutive phases and does not accept {declared}"
            )
        return None
    if len(declared) != 1:
        raise ValueError(f"{key} requires exactly one b_regime_schedule declaration")
    raw = parameters[declared[0]]
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",")]
        raw = (
            [int(part) for part in parts]
            if all(re.fullmatch(r"[+-]?\d+", part) for part in parts)
            else None
        )
    if (
        not isinstance(raw, (list, tuple))
        or not raw
        or any(isinstance(item, bool) or not isinstance(item, Integral) for item in raw)
    ):
        raise ValueError("b_regime_schedule must contain nonboolean integer indices")
    schedule = [int(item) for item in raw]
    if not all(0 <= item < phases for item in schedule):
        raise ValueError(
            f"b_regime_schedule references a regime outside 0..{phases - 1}"
        )
    return schedule


def canonicalise_pymdp_phase_transitions(
    value: Any,
    *,
    key: str,
    num_states: int,
    num_actions: int | None,
    parameters: Dict[str, Any],
    provenance: Dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[int] | None]:
    """Validate each authored phase and return its canonical tensor and schedule."""
    raw = numeric_array(value, key)
    if raw.ndim not in {2, 3, 4}:
        raise ValueError(f"{key} must be a transition matrix, tensor or phase stack")
    if raw.ndim in {2, 3}:
        raw = raw[np.newaxis, ...]
    if not raw.shape[0]:
        raise ValueError(f"{key} must declare at least one phase")
    schedule = pymdp_regime_schedule(key, parameters, phases=raw.shape[0])
    order = declared_b_order(parameters, name="B" + key[1:].lower())
    if raw.ndim == 4 and not stored_b_order(order, provenance or {}):
        # A stack has one physical axis order for all phases. Intersect
        # stochastic evidence before choosing the canonical default.
        candidates = b_shape_orders(
            raw.shape[1:], states=num_states, actions=num_actions
        )
        possible = candidates
        for phase in raw:
            possible = stochastic_b_orders(
                phase, phase.shape, possible, atol=DECLARED_PROBABILITY_MASS_ATOL
            )
        compatible = possible or candidates
        if compatible:
            order = (
                CANONICAL_B_ORDER if CANONICAL_B_ORDER in compatible else compatible[0]
            )
    phases = []
    for index, phase in enumerate(raw):
        try:
            canonical, _ = canonicalise_b_matrix(
                phase,
                num_states=num_states,
                num_actions=num_actions,
                model_parameters={"b_tensor_order": order},
                b_provenance=provenance,
                strict_types=True,
            )
        except ValueError as error:
            raise ValueError(f"{key} phase {index}: {error}") from error
        phases.append(canonical)
    return np.asarray(phases, dtype=np.float64), schedule


def unsupported_composition_reason(kinds: frozenset[ModelKind]) -> str:
    """Receipt reason for a composed spec that no backend renders whole.

    The single stable ``unsupported-composition:`` prefix is the grep anchor
    for dispatch receipts: the spec declares the linear-Gaussian family
    alongside other families, so rendering the single winner would silently
    drop the rest.
    """
    others = [
        kind.value
        for kind in _KIND_PRECEDENCE
        if kind in kinds and kind is not ModelKind.CONTINUOUS
    ]
    return (
        "unsupported-composition: "
        + " × ".join(["continuous", *others])
        + " — the spec declares the linear-Gaussian (F/H/Q/R) family "
        "alongside additional model families; no framework renders the "
        "composition whole, so it is refused rather than silently rendered "
        "as one family with the other dropped"
    )


def unsupported_nonstationary_reason(kinds: frozenset[ModelKind]) -> str:
    """Receipt reason for a nonstationary spec a backend cannot express.

    The single stable ``unsupported-nonstationary:`` prefix is the grep
    anchor for dispatch receipts: the spec declares time-indexed or
    regime-switched transitions, and a backend that renders one static
    transition tensor would silently drop the time variation instead of
    refusing.
    """
    others = [
        kind.value
        for kind in _KIND_PRECEDENCE
        if kind in kinds and kind is not ModelKind.NONSTATIONARY
    ]
    return (
        "unsupported-nonstationary: "
        + " × ".join(["nonstationary", *others])
        + " — the spec declares time-indexed (B_t) or regime-switched "
        "(B_regime + b_regime_schedule) transitions; this backend renders "
        "a single static transition tensor and cannot express time "
        "variation, so it is refused rather than silently rendered with "
        "static dynamics"
    )


def build_canonical_pomdp_spec(gnn_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copied GNN spec with canonical POMDP matrices and provenance."""
    from gnn.render.execution_contracts import execution_contract

    if execution_contract(gnn_spec) is not None:
        raise ValueError(
            "unsupported-execution-contract: semantic models cannot be canonicalized as flat POMDPs"
        )
    spec = deepcopy(gnn_spec)
    initial = spec.get("initialparameterization") or spec.get(
        "initial_parameterization"
    )
    if not isinstance(initial, dict):
        raise ValueError("GNN spec requires initialparameterization")
    _require_keys(initial, ("A", "B", "C", "D"))

    model_parameters = dict(spec.get("model_parameters") or {})
    _require_state_only_likelihood(model_parameters)
    num_states = _first_int(
        model_parameters.get("num_hidden_states"),
        model_parameters.get("num_states"),
        spec.get("num_states"),
        len(initial.get("D") or []),
    )
    num_observations = _first_int(
        model_parameters.get("num_obs"),
        model_parameters.get("num_observations"),
        spec.get("num_observations"),
        len(initial.get("A") or []),
    )
    num_actions = _first_int(
        model_parameters.get("num_actions"),
        model_parameters.get("num_controls"),
        spec.get("num_actions"),
        len(initial.get("E") or []),
        _infer_num_actions_from_b(initial["B"], num_states=num_states),
    )

    provenance = dict(spec.get("matrix_provenance") or {})
    canonical_b, b_provenance = canonicalise_b_matrix(
        initial["B"],
        num_states=num_states,
        num_actions=num_actions,
        model_parameters=model_parameters,
        b_provenance=provenance.get("B"),
    )
    action_count = len(canonical_b[0][0]) if canonical_b else num_actions

    canonical_initial: Dict[str, Any] = {
        "A": normalise_matrix_columns(initial["A"], name="A"),
        "B": canonical_b,
        "C": np.asarray(initial["C"], dtype=np.float64)
        .reshape(-1)
        .astype(float)
        .tolist(),
        "D": normalise_vector(initial["D"], name="D"),
    }
    if len(canonical_initial["A"]) != num_observations or any(
        len(row) != num_states for row in canonical_initial["A"]
    ):
        raise ValueError("A shape does not match declared observation/state dimensions")
    if (
        len(canonical_initial["D"]) != num_states
        or len(canonical_initial["C"]) != num_observations
    ):
        raise ValueError(
            "C/D lengths do not match declared observation/state dimensions"
        )
    if not np.isfinite(canonical_initial["C"]).all():
        raise ValueError("C must contain finite preferences")
    if "E" in initial:
        canonical_initial["E"] = normalise_vector(initial["E"], name="E")
        if len(canonical_initial["E"]) != action_count:
            raise ValueError("E length does not match declared action count")
    for key, value in initial.items():
        if key not in canonical_initial and not _is_active_inference_matrix_key(key):
            canonical_initial[key] = deepcopy(value)

    model_parameters.update(
        {
            "num_hidden_states": num_states,
            "num_obs": num_observations,
            "num_actions": action_count,
            "b_tensor_order": CANONICAL_B_ORDER,
        }
    )
    spec["model_parameters"] = model_parameters
    spec["initialparameterization"] = canonical_initial
    spec["initial_parameterization"] = canonical_initial

    existing_b = dict(provenance.get("B") or {})
    provenance["B"] = {
        **existing_b,
        **b_provenance,
        "derived": existing_b.get("derived", False) or b_provenance["normalized"],
    }
    for key in ("A", "C", "D", "E"):
        if key in canonical_initial and key not in provenance:
            provenance[key] = {
                "source": "initialparameterization",
                "shape": nested_shape(canonical_initial[key]),
                "derived": False,
            }
        if key in canonical_initial and not np.array_equal(
            np.asarray(initial[key]),
            np.asarray(canonical_initial[key]).reshape(np.asarray(initial[key]).shape),
        ):
            provenance[key] = {
                **provenance[key],
                "derived": True,
                "normalization": "declared_precision_mass_correction",
                "source_values": deepcopy(initial[key]),
            }
    spec["matrix_provenance"] = provenance

    structured = dict(spec.get("structured_pomdp") or {})
    structured["matrix_provenance"] = provenance
    structured["canonical_b_order"] = CANONICAL_B_ORDER
    spec["structured_pomdp"] = structured
    spec["canonical_pomdp_schema"] = "canonical_pomdp_v1"
    return spec
