"""The energy functional profile extends Step 10 without editing the pinned survey."""

from typing import Any, NamedTuple

from .bridge import load_ontology_bridge


class _Functional(NamedTuple):
    abbreviation: str
    name: str
    identifier: str
    description: str


_FUNCTIONALS = {
    "VariationalFreeEnergy": _Functional(
        "VFE",
        "Variational Free Energy",
        "term-variational-free-energy",
        "A functional of beliefs given observations. It bounds negative log evidence from above.",
    ),
    "ExpectedFreeEnergy": _Functional(
        "EFE",
        "Expected Free Energy",
        "term-expected-free-energy",
        "A prospective policy score under predicted outcomes and states. Specify the sign, "
        "horizon, preferences and information terms for comparisons.",
    ),
    "GeneralizedFreeEnergy": _Functional(
        "GFE",
        "Generalized Free Energy",
        "term-generalized-free-energy",
        "A variational objective over policies, states and unobserved outcomes. "
        "Specify the observed time boundary, outcome priors and policy prior.",
    ),
}


def add_functional_terms(terms: dict[str, Any]) -> None:
    """Extend the default vocabulary while preserving the audited URI metadata."""
    for label, functional in _FUNCTIONALS.items():
        terms.setdefault(label, {})["description"] = functional.description


def functional_metadata(
    label: str, bridge: dict[str, Any] | None
) -> dict[str, str | None] | None:
    """Identify a named functional using the published term, independently of survey coverage."""
    functional = _FUNCTIONALS.get(label)
    if functional is None:
        return None
    if bridge is None:
        try:
            bridge = load_ontology_bridge()
        except (OSError, ValueError):
            bridge = {}
    terms = bridge.get("terms")
    entry = terms.get(functional.name) if isinstance(terms, dict) else None
    verified = (
        isinstance(entry, dict)
        and entry.get("status") == "published"
        and entry.get("id") == functional.identifier
    )
    return {
        "abbreviation": functional.abbreviation,
        "id": functional.identifier if verified else None,
        "term": functional.name,
    }
