"""Model-kind taxonomy and structural detection (stdlib-only leaf).

This module owns GNN's model-kind classification: the :class:`ModelKind`
enum, the typed-field predicates, :func:`detect_model_kinds` (the composed
kind set) and :func:`detect_model_kind` (the single precedence winner). It
imports only the standard library, so the headless extraction path, the
importer reader and downstream consumers can classify a model without
loading NumPy or the render stack.

``gnn.render.pomdp_contract`` re-exports every public name here unchanged;
both import paths resolve to the same objects.

Detection reads ONLY typed fields (``gnn_section``, declared matrix keys,
explicit agent and factor counts, ``model_parameters``); prose never changes
a classification. :func:`model_kinds_from_extraction` classifies a
``gnn.extract`` payload (``POMDPStateSpace.to_dict()``, schema 1.x) and agrees
with :func:`detect_pomdp_space_model_kinds` on the state space it came from.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "ModelKind",
    "MODEL_KIND_PRECEDENCE",
    "declares_thrml_coupled_agents",
    "detect_model_kind",
    "detect_model_kinds",
    "detect_pomdp_space_model_kind",
    "detect_pomdp_space_model_kinds",
    "extraction_spec_view",
    "model_kinds_from_extraction",
]


class ModelKind(Enum):
    """Detected model structure from the GNN spec.

    FLAT — single-factor POMDP (the common case).
    FACTORED — multiple independent hidden state factors.
    HIERARCHICAL — multi-level state hierarchy.
    MULTI_AGENT — multiple coordinated agents.
    HYBRID — discrete and continuous families declared together
    (explicit A/B/C/D[/E] keys AND an F/H/Q/R or Gaussian-prior block);
    no backend renders the mix whole.
    STRUCTURAL — structural wrapper (no discrete or continuous
    parameterization; render-only / informational).
    LEARNING — parameter learning (Dirichlet priors, etc.).
    CONTINUOUS — continuous state/observation spaces.
    NONSTATIONARY — time-indexed (B_t) or regime-switched (B_regime +
    schedule) transitions. Precedence note: a time-varying discrete model
    is NONSTATIONARY, not STRUCTURAL — it keeps its discrete A/B/C/D[/E]
    machinery and dispatches to the switching-capable route; STRUCTURAL
    remains the no-parameterization blanket case.
    """

    FLAT = "flat"
    FACTORED = "factored"
    HIERARCHICAL = "hierarchical"
    MULTI_AGENT = "multi_agent"
    HYBRID = "hybrid"
    STRUCTURAL = "structural"
    LEARNING = "learning"
    CONTINUOUS = "continuous"
    NONSTATIONARY = "nonstationary"


def _is_active_inference_matrix_key(key: str) -> bool:
    """Return whether an InitialParameterization key names a matrix/vector contract."""
    return key in {"A", "B", "C", "D", "E"} or any(
        key.startswith(f"{prefix}_") for prefix in ("A", "B", "C", "D", "E")
    )


def declares_thrml_coupled_agents(spec: Dict[str, Any]) -> bool:
    """Recognize a typed source boundary without admitting its values."""
    structured = spec.get("structured_pomdp")
    return any(
        isinstance(initial, dict) and "thrml_coupled_agents" in initial
        for initial in (
            spec.get("initialparameterization"),
            spec.get("initial_parameterization"),
            structured.get("matrices") if isinstance(structured, dict) else None,
        )
    )


_AGENT_MATRIX_KEY = re.compile(r"^[ABCDE]_agent\d+", re.IGNORECASE)
_AGENT_CONTINUOUS_KEY = re.compile(
    r"^(F|H|Q|R|prior_mean|prior_cov|goal_mean|control_gain)_agent[1-9]\d*$"
)
_LEVEL_MATRIX_KEY = re.compile(r"^[ABCDE]_level\d+", re.IGNORECASE)
_DIRICHLET_PRIOR_KEY = re.compile(r"^dirichlet_[ABCDE]$", re.IGNORECASE)
_CONTINUOUS_PARAM_KEYS = frozenset({"F", "H", "Q", "R"})
_FACTOR_CONTINUOUS_KEY = re.compile(
    r"^(F|H|Q|R|prior_mean|prior_cov)_f\d+$", re.IGNORECASE
)


_TIME_INDEXED_MATRIX_KEY = re.compile(r"^[ABCDE]_t(?:\d*|_\w+)$", re.IGNORECASE)
_REGIME_SWITCHED_MATRIX_KEY = re.compile(r"^[ABCDE]_regime(?:\d*|_\w+)$", re.IGNORECASE)
_NONSTATIONARY_SCHEDULE_KEYS = frozenset(
    {"b_regime_schedule", "regime_schedule", "b_schedule", "b_t_schedule"}
)


def _structured_matrix_keys(gnn_spec: Dict[str, Any]) -> List[str]:
    """Return raw (pre-composition) matrix key names from the spec.

    Per-level / per-agent matrix declarations survive canonicalization only
    inside ``structured_pomdp['matrices']`` — the top-level
    ``initialparameterization`` holds the composed joint A/B/C/D.
    """
    structured = gnn_spec.get("structured_pomdp")
    if not isinstance(structured, dict):
        return []
    matrices = structured.get("matrices")
    if not isinstance(matrices, dict):
        return []
    return [str(key) for key in matrices]


MODEL_KIND_PRECEDENCE: Tuple[ModelKind, ...] = (
    ModelKind.MULTI_AGENT,
    ModelKind.HYBRID,
    ModelKind.HIERARCHICAL,
    ModelKind.CONTINUOUS,
    ModelKind.NONSTATIONARY,
    ModelKind.LEARNING,
    ModelKind.FACTORED,
    ModelKind.STRUCTURAL,
    ModelKind.FLAT,
)


def detect_model_kinds(gnn_spec: Dict[str, Any]) -> frozenset[ModelKind]:
    """Detect the full composed model-kind set from a GNN spec — structurally.

    The composed counterpart of :func:`detect_model_kind`: every typed-field
    predicate is evaluated independently and ALL matching kinds are returned,
    so a spec that declares both a linear-Gaussian parameterization and
    multiple agents classifies as ``{CONTINUOUS, MULTI_AGENT}`` instead of
    silently collapsing to the first match of the precedence chain. Dispatch
    consumers render a single family at most; a non-singleton set therefore
    means the spec's families must be refused with an explicit
    unsupported-composition receipt (or rendered on every matching family)
    rather than silently rendered as the winner alone.
    ``HYBRID`` is the discrete+continuous family-mix case (explicit
    A/B/C/D[/E] contract keys declared alongside an F/H/Q/R or
    Gaussian-prior block); it is a composition like any other, so dispatch
    refuses it via the unsupported-composition receipt.

    Detection reads ONLY typed fields: the ``gnn_section`` value (the raw
    ``## GNNSection`` header, propagated by the extractor), declared matrix
    key patterns in ``structured_pomdp['matrices']``, explicit agent counts,
    and explicit ``model_parameters`` keys. Free-text scanning of the spec
    is deliberately gone: prose in a ModelName or annotation must never
    change how a model renders.

    Semantics shared with :func:`detect_model_kind`:

    - an explicit ``model_kind == "structural"`` stamp is the producer's
      authoritative classification and returns ``{STRUCTURAL}``;
    - when no family predicate matches, the set is ``{FLAT}`` for a spec
      with at least one discrete ``A/B/C/D[/E]`` contract key, else
      ``{STRUCTURAL}`` (the no-parameterization blanket case).
    """
    # An explicit structural stamp wins (mirrors is_continuous_spec's
    # ``model_kind == "continuous"`` check for the producer-classified case):
    # the producer already classified this spec — e.g. pomdp_processor's
    # structural spec view — so do not second-guess it with predicates.
    if gnn_spec.get("model_kind") == "structural":
        return frozenset({ModelKind.STRUCTURAL})
    initial = gnn_spec.get("initialparameterization") or gnn_spec.get(
        "initial_parameterization", {}
    )
    if not isinstance(initial, dict):
        raise ValueError(
            f"initialparameterization must be a mapping, got {type(initial).__name__}"
        )
    initial_keys = [str(key) for key in initial]
    matrix_keys = _structured_matrix_keys(gnn_spec)
    all_keys = initial_keys + matrix_keys
    section = str(gnn_spec.get("gnn_section") or "").lower()
    model_params = gnn_spec.get("model_parameters", {})
    if not isinstance(model_params, dict):
        model_params = {}

    kinds: set[ModelKind] = set()

    # Multi-agent: an explicit agent count > 1 or per-agent matrix keys.
    nr_agents = initial.get("nr_agents", model_params.get("nr_agents", 1))
    try:
        nr_agents = int(nr_agents)
    except (TypeError, ValueError):
        nr_agents = 1
    if (
        nr_agents > 1
        or declares_thrml_coupled_agents(gnn_spec)
        or any(
            _AGENT_MATRIX_KEY.match(key) or _AGENT_CONTINUOUS_KEY.fullmatch(key)
            for key in all_keys
        )
    ):
        kinds.add(ModelKind.MULTI_AGENT)

    # Hybrid: discrete A/B/C/D[/E] contract keys declared alongside an
    # explicit linear-Gaussian parameterization (F/H/Q/R or a Gaussian
    # prior) — a family mix no backend renders whole, refused at dispatch
    # with an unsupported-composition receipt. The contract-key predicate
    # matches discrete A–E keys only, so a flat continuous spec
    # (F/H/Q/R with no A–E key) never classifies hybrid.
    if any(_is_active_inference_matrix_key(key) for key in all_keys) and (
        _CONTINUOUS_PARAM_KEYS.issubset(set(initial_keys))
        or {"prior_mean", "prior_cov"}.issubset(set(initial_keys))
    ):
        kinds.add(ModelKind.HYBRID)

    # Hierarchical: declared section or per-level matrix keys.
    if "hierarchical" in section or any(
        _LEVEL_MATRIX_KEY.match(key) for key in all_keys
    ):
        kinds.add(ModelKind.HIERARCHICAL)

    # Continuous: declared section or an explicit continuous
    # parameterization (F/H/Q/R system matrices or a Gaussian prior).
    if (
        "continuous" in section
        or _CONTINUOUS_PARAM_KEYS.issubset(set(initial_keys))
        or {"prior_mean", "prior_cov"}.issubset(set(initial_keys))
        # Per-factor continuous keys from a factored LGSSM (F_fN/H_fN/...)
        # satisfy the CONTINUOUS family the same way flat F/H/Q/R do —
        # without this, a per-factor spec classifies {FACTORED} only and
        # the generic discrete path demands static A/B/C/D keys.
        or any(_FACTOR_CONTINUOUS_KEY.fullmatch(str(key)) for key in initial_keys)
        or any(_AGENT_CONTINUOUS_KEY.fullmatch(str(key)) for key in initial_keys)
    ):
        kinds.add(ModelKind.CONTINUOUS)

    # Nonstationary: time-indexed (B_t) or regime-switched (B_regime)
    # transition keys, an explicit schedule parameter, or a declared
    # nonstationary GNN section. Precedence note: a time-varying discrete
    # model is NONSTATIONARY, not STRUCTURAL — it keeps its discrete
    # A/B/C/D[/E] machinery and dispatches to the switching-capable
    # route (pymdp), while STRUCTURAL stays the no-parameterization
    # blanket case.
    if (
        "nonstationary" in section
        or any(_TIME_INDEXED_MATRIX_KEY.match(key) for key in all_keys)
        or any(_REGIME_SWITCHED_MATRIX_KEY.match(key) for key in all_keys)
        or any(key in model_params for key in _NONSTATIONARY_SCHEDULE_KEYS)
    ):
        kinds.add(ModelKind.NONSTATIONARY)

    # Learning: declared section or explicit Dirichlet prior parameter keys
    # (a prose mention of "Dirichlet" in an annotation must not reroute).
    if "learning" in section or any(
        _DIRICHLET_PRIOR_KEY.match(key) for key in initial_keys
    ):
        kinds.add(ModelKind.LEARNING)

    # Factored: explicit num_factors declaration.
    num_factors = model_params.get("num_factors", 1)
    try:
        num_factors = int(num_factors)
    except (TypeError, ValueError):
        num_factors = 1
    if num_factors > 1:
        kinds.add(ModelKind.FACTORED)

    if not kinds:
        # No family predicate matched: STRUCTURAL is the blanket/wrapper case
        # (declares boundary structure only — no categorical A/B/C/D[/E]
        # contract key); a spec with at least one contract key falls through
        # to FLAT. Render-only / informational: structural wrappers are never
        # forced through the discrete render path.
        if any(
            _is_active_inference_matrix_key(key) or _DIRICHLET_PRIOR_KEY.match(key)
            for key in all_keys
        ):
            kinds.add(ModelKind.FLAT)
        else:
            kinds.add(ModelKind.STRUCTURAL)

    return frozenset(kinds)


def detect_model_kind(gnn_spec: Dict[str, Any]) -> ModelKind:
    """Single-winner kind: the max-precedence member of detect_model_kinds.

    Stable classification used by per-kind dispatch
    (precedence MULTI_AGENT > HYBRID > HIERARCHICAL > CONTINUOUS >
    NONSTATIONARY >
    LEARNING > FACTORED > STRUCTURAL > FLAT). A composed spec — e.g.
    continuous
    F/H/Q/R parameters plus ``nr_agents > 1`` — classifies to its most
    specific kind here and to the full set under :func:`detect_model_kinds`;
    dispatch consumers must consult the kind set so a composed spec is
    refused or rendered on every matching family, never silently rendered
    as the winner alone.
    """
    kinds = detect_model_kinds(gnn_spec)
    for kind in MODEL_KIND_PRECEDENCE:
        if kind in kinds:
            return kind
    raise AssertionError(  # pragma: no cover - kinds is never empty
        f"model-kind detection returned an empty kind set: {kinds}"
    )


def _pomdp_space_view(pomdp_space: Any) -> Dict[str, Any]:
    """Mirror an extracted POMDPStateSpace into the spec shape detection reads."""
    return {
        "gnn_section": getattr(pomdp_space, "gnn_section", None),
        "initialparameterization": getattr(
            pomdp_space, "initial_parameterization", None
        )
        or {},
        "model_parameters": getattr(pomdp_space, "model_parameters", None) or {},
        "structured_pomdp": {
            "matrices": getattr(pomdp_space, "matrices", None) or {},
        },
    }


def detect_pomdp_space_model_kind(pomdp_space: Any) -> ModelKind:
    """Classify an extracted POMDPStateSpace through the shared taxonomy.

    Mirrors the extractor's own view (``initial_parameterization``,
    ``matrices``, ``gnn_section``, ``model_parameters``) into the spec shape
    ``detect_model_kind`` reads, so the render pipeline and direct spec
    callers agree on one classification — in particular, a structural
    blanket wrapper is STRUCTURAL, never a discrete POMDP.
    """
    return detect_model_kind(_pomdp_space_view(pomdp_space))


def detect_pomdp_space_model_kinds(pomdp_space: Any) -> frozenset[ModelKind]:
    """Composed kind set for an extracted POMDPStateSpace.

    Mirrors the extractor's own view into the spec shape
    :func:`detect_model_kinds` reads, so the render pipeline can refuse
    compositions (e.g. continuous × multi-agent) with an explicit receipt
    instead of silently rendering the single-winner family.
    """
    return detect_model_kinds(_pomdp_space_view(pomdp_space))


def extraction_spec_view(
    payload: Mapping[str, Any], *, gnn_section: Optional[str] = None
) -> Dict[str, Any]:
    """Return the detection view of a ``gnn.extract`` payload.

    ``payload`` is ``POMDPStateSpace.to_dict()`` (extraction schema 1.x), as
    printed by ``python -m gnn.extract``. The view carries the same four
    typed fields :func:`detect_pomdp_space_model_kinds` reads. ``gnn_section``
    overrides the payload's own value (payloads written before the field was
    added do not carry it). The extractor's ``model_kind`` stamp is not part
    of the view, matching the state-space path.
    """
    section = gnn_section if gnn_section is not None else payload.get("gnn_section")
    initial = payload.get("initial_parameterization")
    model_parameters = payload.get("model_parameters")
    matrices = payload.get("matrices")
    return {
        "gnn_section": section,
        "initialparameterization": dict(initial)
        if isinstance(initial, Mapping)
        else {},
        "model_parameters": (
            dict(model_parameters) if isinstance(model_parameters, Mapping) else {}
        ),
        "structured_pomdp": {
            "matrices": dict(matrices) if isinstance(matrices, Mapping) else {},
        },
    }


def model_kinds_from_extraction(
    payload: Mapping[str, Any], *, gnn_section: Optional[str] = None
) -> frozenset[ModelKind]:
    """Composed kind set for a ``gnn.extract`` payload.

    Equal to :func:`detect_pomdp_space_model_kinds` on the state space the
    payload was serialised from; see :func:`extraction_spec_view`.
    """
    return detect_model_kinds(extraction_spec_view(payload, gnn_section=gnn_section))
