#!/usr/bin/env python3
"""Pinned consumer view of the Active Inference Ontology vocabulary bridge.

The ontology repository publishes ``GNN/act_inf_ontology_terms.json`` (schema
``active-inference-ontology/gnn-terms/v1``): every release-v5 label with a
stable ``term-*`` identifier, plus the resolution status of the 64 labels the
bundled GNN vocabulary declares. GNN keeps a byte-exact copy at
``active_inference_ontology_terms.json`` beside this module and records its
provenance in ``ontology-pin.json``; ``scripts/check_ontology_pin.py`` fails
when the copy and the pin disagree.

Resolution rule for annotations: a declared label whose ``status`` is
``resolved`` maps to its ``term-*`` identifier; a declared label whose
``status`` is ``unresolved`` has no counterpart in ontology release v5 and is
reported as such, never given an invented identifier. Labels outside the
audited declared set are reported as ``not_declared``.

The ``obo:ACTO_*`` / ``obo:TEMP_*`` values carried by the bundled GNN
vocabulary are declared metadata only. No ACTO ontology exists in the OBO
Foundry, Bioregistry, or OLS4, so those prefixes are never emitted as
identifiers by any code path in this package.

All helpers are deterministic: file reads and hashing only; no network, clock,
or randomness.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, NamedTuple, Optional, Tuple, cast

ONTOLOGY_BRIDGE_SCHEMA = "active-inference-ontology/gnn-terms/v1"
ONTOLOGY_BRIDGE_FILENAME = "active_inference_ontology_terms.json"
ONTOLOGY_PIN_FILENAME = "ontology-pin.json"
ONTOLOGY_PIN_REQUIRED_KEYS = (
    "repository",
    "commit",
    "release",
    "path",
    "sha256",
    "sourceSha256",
    "exportSha256",
)

DECLARED_STATUS_RESOLVED = "resolved"
DECLARED_STATUS_UNRESOLVED = "unresolved"
DECLARED_STATUS_NOT_DECLARED = "not_declared"
DECLARED_STATUS_BRIDGE_UNAVAILABLE = "bridge_unavailable"
DECLARED_STATUSES = (
    DECLARED_STATUS_RESOLVED,
    DECLARED_STATUS_UNRESOLVED,
    DECLARED_STATUS_NOT_DECLARED,
    DECLARED_STATUS_BRIDGE_UNAVAILABLE,
)

RESOLVED_ID_PREFIX = "term-"
UNRESOLVED_REASON = "not in ontology release v5"
UNDECLARED_REASON = "label is not in the audited declared set"
BRIDGE_UNAVAILABLE_REASON = "pinned ontology bridge unavailable"

DeclaredIndex = Dict[str, Dict[str, Any]]
"""Case-folded declared label -> the bridge's ``declared`` entry for it."""


def ontology_dir() -> Path:
    """Directory owning the pinned bridge copy and its pin record."""
    return Path(__file__).resolve().parent


def ontology_bridge_path() -> Path:
    """Path of the pinned bridge copy inside the package."""
    return ontology_dir() / ONTOLOGY_BRIDGE_FILENAME


def ontology_pin_path() -> Path:
    """Path of the pin record for the pinned bridge copy."""
    return ontology_dir() / ONTOLOGY_PIN_FILENAME


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of ``path`` (chunked read)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _mapping(value: Any) -> Dict[str, Any]:
    """Return ``value`` when it is a JSON object, else an empty mapping."""
    return cast(Dict[str, Any], value) if isinstance(value, dict) else {}


@lru_cache(maxsize=4)
def load_ontology_bridge(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and structurally validate a vocabulary bridge document.

    ``path`` defaults to the pinned copy beside this module, then the
    repo-relative ``src/gnn/ontology/...`` location for source checkouts.

    Raises:
        FileNotFoundError: Neither candidate exists.
        ValueError: The document is not a bridge of the supported schema, or
            its ``declared``/``terms`` blocks are missing or malformed.

    Cached per path; call ``load_ontology_bridge.cache_clear()`` after
    replacing a copy in place.
    """
    candidates = (
        [Path(path)]
        if path is not None
        else [
            ontology_bridge_path(),
            Path("src/gnn/ontology") / ONTOLOGY_BRIDGE_FILENAME,
        ]
    )
    source = next((candidate for candidate in candidates if candidate.exists()), None)
    if source is None:
        raise FileNotFoundError(
            "ontology bridge not found: " + ", ".join(str(c) for c in candidates)
        )

    with open(source, encoding="utf-8") as handle:
        return _validated_bridge(json.load(handle))


def _validated_bridge(document: Any) -> Dict[str, Any]:
    if not isinstance(document, dict):
        raise ValueError("ontology bridge must be a JSON object")
    if document.get("schema") != ONTOLOGY_BRIDGE_SCHEMA:
        raise ValueError(
            f"unsupported ontology bridge schema: {document.get('schema')!r}"
        )
    declared = document.get("declared")
    terms = document.get("terms")
    if not isinstance(declared, dict) or not declared:
        raise ValueError("ontology bridge declares no labels")
    if not isinstance(terms, dict) or not terms:
        raise ValueError("ontology bridge carries no terms")
    for label, entry in declared.items():
        status = entry.get("status") if isinstance(entry, dict) else None
        if status not in (DECLARED_STATUS_RESOLVED, DECLARED_STATUS_UNRESOLVED):
            raise ValueError(
                f"ontology bridge declared label {label!r} has an unknown status"
            )
    return document


def load_ontology_pin(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and structurally validate the bridge copy's pin record.

    Raises:
        FileNotFoundError: The pin record does not exist.
        ValueError: The record is not an object or misses a required field.
    """
    source = Path(path) if path is not None else ontology_pin_path()
    if not source.exists():
        raise FileNotFoundError(f"ontology pin not found: {source}")
    with open(source, encoding="utf-8") as handle:
        return _validated_pin(json.load(handle))


def _validated_pin(pin: Any) -> Dict[str, Any]:
    if not isinstance(pin, dict):
        raise ValueError("ontology pin must be a JSON object")
    missing = [
        key for key in ONTOLOGY_PIN_REQUIRED_KEYS if not _is_nonempty_str(pin.get(key))
    ]
    if missing:
        raise ValueError(
            "ontology pin is missing required fields: " + ", ".join(missing)
        )
    return pin


def verify_ontology_pin(
    bridge_path: Optional[Path] = None,
    pin_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify the pinned bridge copy against its pin record.

    Checks, each appended to ``errors`` when it fails:

    1. the copy exists and its SHA-256 equals ``pin['sha256']``;
    2. the bridge schema equals ``pin['schema']`` (when present) and the
       module's supported schema, and its release equals ``pin['release']``;
    3. the bridge's embedded ``source.sha256`` / ``export.sha256`` equal the
       pin's ``sourceSha256`` / ``exportSha256``;
    4. the bridge's declared/term counts agree with its own ``counts`` block;
    5. every resolved declared label carries the ``term-*`` identifier of its
       referenced term, and every unresolved declared label carries none;
    6. declared labels and term names are each unique under case-folding.

    Returns a JSON-serialisable summary (``verified``, ``errors``, ``sha256``,
    ``pin``, ``bridge``); verification failures are reported, not raised.
    """
    summary, _ = _verify_snapshot(
        bridge_path, pin_path, parse=lambda raw, _: json.loads(raw.decode("utf-8"))
    )
    return summary


def _verify_snapshot(
    bridge_path: Optional[Path] = None,
    pin_path: Optional[Path] = None,
    *,
    parse: Callable[[bytes, str], Any],
) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Hash and validate the same bytes, independent of the label lookup cache.

    The exchange reader supplies its stricter JSON parser and uses the returned
    document for label resolution only after verification succeeds.
    """
    errors: list[str] = []
    summary: Dict[str, Any] = {
        "verified": False,
        "errors": errors,
        "sha256": None,
        "pin": None,
        "bridge": None,
    }
    copy = Path(bridge_path) if bridge_path is not None else ontology_bridge_path()
    pin_file = Path(pin_path) if pin_path is not None else ontology_pin_path()

    try:
        pin = _validated_pin(parse(pin_file.read_bytes(), "ontology pin"))
    except (OSError, ValueError, RecursionError) as exc:
        errors.append(f"pin record unreadable: {exc}")
        return summary, None
    summary["pin"] = {key: pin.get(key) for key in ONTOLOGY_PIN_REQUIRED_KEYS}

    try:
        raw = copy.read_bytes()
    except FileNotFoundError:
        errors.append(f"pinned bridge copy missing: {copy}")
        return summary, None
    except OSError as exc:
        errors.append(f"pinned bridge copy unreadable: {exc}")
        return summary, None
    actual = hashlib.sha256(raw).hexdigest()
    summary["sha256"] = actual
    if actual != pin["sha256"]:
        errors.append(
            f"pinned bridge copy SHA-256 {actual} does not match the pin {pin['sha256']}"
        )

    try:
        bridge = _validated_bridge(parse(raw, "pinned bridge"))
    except (ValueError, RecursionError) as exc:
        errors.append(f"pinned bridge copy invalid: {exc}")
        return summary, None

    release = _mapping(bridge.get("release")).get("version")
    summary["bridge"] = {
        "schema": bridge.get("schema"),
        "release": release,
        "counts": bridge.get("counts"),
    }
    if "schema" in pin and bridge.get("schema") != pin["schema"]:
        errors.append(
            f"bridge schema {bridge.get('schema')!r} does not match the pin {pin['schema']!r}"
        )

    if release != pin["release"]:
        errors.append(
            f"bridge release {release!r} does not match the pin {pin['release']!r}"
        )

    source = _mapping(bridge.get("source"))
    export = _mapping(bridge.get("export"))
    for label, pin_key, embedded in (
        ("source", "sourceSha256", source.get("sha256")),
        ("export", "exportSha256", export.get("sha256")),
    ):
        if embedded != pin[pin_key]:
            errors.append(
                f"bridge {label} digest {embedded} does not match the pin {pin[pin_key]}"
            )

    declared = bridge["declared"]
    terms = bridge["terms"]
    counts = _mapping(bridge.get("counts"))
    for label, expected in (
        ("declaredLabels", len(declared)),
        ("terms", len(terms)),
    ):
        recorded = counts.get(label)
        if recorded is not None and recorded != expected:
            errors.append(
                f"bridge counts.{label} records {recorded} but the document carries {expected}"
            )
    resolved = sum(
        1
        for entry in declared.values()
        if entry.get("status") == DECLARED_STATUS_RESOLVED
    )
    recorded_resolved = counts.get("resolvedDeclaredLabels")
    if recorded_resolved is not None and recorded_resolved != resolved:
        errors.append(
            "bridge counts.resolvedDeclaredLabels records "
            f"{recorded_resolved} but {resolved} declared labels are resolved"
        )

    unresolved = len(declared) - resolved
    recorded_unresolved = counts.get("unresolvedDeclaredLabels")
    if type(recorded_unresolved) is not int or recorded_unresolved != unresolved:
        errors.append(
            "bridge counts.unresolvedDeclaredLabels records "
            f"{recorded_unresolved} but {unresolved} declared labels are unresolved"
        )

    for section, entries in (("declared", declared), ("terms", terms)):
        seen: dict[str, str] = {}
        for label in sorted(entries):
            folded = label.casefold()
            if folded in seen:
                errors.append(
                    f"bridge {section} keys {seen[folded]!r} and {label!r} have a casefold collision"
                )
            else:
                seen[folded] = label

    for label, entry in sorted(declared.items()):
        identifier = entry.get("id")
        if entry.get("status") == DECLARED_STATUS_RESOLVED:
            if not _is_nonempty_str(identifier) or not str(identifier).startswith(
                RESOLVED_ID_PREFIX
            ):
                errors.append(
                    f"resolved declared label {label!r} lacks a {RESOLVED_ID_PREFIX}* identifier"
                )
                continue
            term_name = entry.get("ontologyTerm")
            term = _mapping(terms.get(term_name)) if isinstance(term_name, str) else {}
            if term.get("id") != identifier:
                errors.append(
                    f"resolved declared label {label!r} identifier {identifier!r} "
                    f"does not match published term {term_name!r}"
                )
        elif identifier is not None:
            errors.append(
                f"unresolved declared label {label!r} carries an identifier ({identifier!r})"
            )

    summary["verified"] = not errors
    return summary, bridge if not errors else None


def ontology_bridge_status() -> Dict[str, Any]:
    """Pin/bridge verification summary for run artifacts.

    Missing, unreadable or schema-invalid pin/copy states already come back
    from :func:`verify_ontology_pin` as ``verified: False`` with the reasons in
    ``errors``, so this wrapper adds no failure mode of its own.
    """
    verification = verify_ontology_pin()
    bridge = verification.get("bridge") or {}
    pin = verification.get("pin") or {}
    return {
        "available": bridge.get("schema") is not None,
        "verified": verification["verified"],
        "schema": bridge.get("schema"),
        "release": bridge.get("release"),
        "sha256": verification.get("sha256"),
        "pin_commit": pin.get("commit"),
        "errors": verification["errors"],
    }


def declared_label_index(bridge: Dict[str, Any]) -> DeclaredIndex:
    """Build the case-folded declared-label index for a bridge document."""
    return {
        str(label).casefold(): entry
        for label, entry in bridge.get("declared", {}).items()
        if isinstance(entry, dict)
    }


class DeclaredResolution(NamedTuple):
    """Resolution of one annotation label against the bridge's declared map."""

    status: str
    identifier: Optional[str]
    ontology_term: Optional[str]
    reason: str


def resolve_declared_label(
    label: str, declared: Optional[DeclaredIndex]
) -> DeclaredResolution:
    """Resolve one annotation label to its ontology identifier.

    ``declared`` is an index from :func:`declared_label_index`; ``None`` means
    the pinned bridge was unavailable, and every label resolves to
    ``bridge_unavailable`` rather than to an invented identifier.
    """
    if declared is None:
        return DeclaredResolution(
            DECLARED_STATUS_BRIDGE_UNAVAILABLE, None, None, BRIDGE_UNAVAILABLE_REASON
        )
    entry = declared.get(label.casefold() if isinstance(label, str) else "")
    if entry is None:
        return DeclaredResolution(
            DECLARED_STATUS_NOT_DECLARED, None, None, UNDECLARED_REASON
        )
    identifier = entry.get("id")
    if entry.get("status") == DECLARED_STATUS_RESOLVED and _is_nonempty_str(identifier):
        return DeclaredResolution(
            DECLARED_STATUS_RESOLVED,
            str(identifier),
            entry.get("ontologyTerm")
            if _is_nonempty_str(entry.get("ontologyTerm"))
            else None,
            "",
        )
    return DeclaredResolution(DECLARED_STATUS_UNRESOLVED, None, None, UNRESOLVED_REASON)


@lru_cache(maxsize=1)
def pinned_declared_index() -> Tuple[Optional[DeclaredIndex], Optional[str]]:
    """Return ``(declared index, error)`` for the pinned bridge copy.

    The index is ``None`` when the copy cannot be loaded, with the failure
    detail in ``error``; callers then report every label as
    ``bridge_unavailable``. Cached; call ``pinned_declared_index.cache_clear()``
    after replacing the copy in place.
    """
    try:
        return declared_label_index(load_ontology_bridge()), None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, f"{BRIDGE_UNAVAILABLE_REASON}: {exc}"


# ---------------------------------------------------------------------------
# Alignment diagnostics for unresolved declared labels (candidate-only)
# ---------------------------------------------------------------------------

ALIGNMENT_DIAGNOSTICS_SCHEMA = "gnn-ontology-alignment-diagnostics-v1"
ALIGNMENT_DEFAULT_LIMIT = 5
ALIGNMENT_ANCHOR_BONUS = 0.5
ALIGNMENT_UNCLASSIFIED = "unclassified"
ALIGNMENT_NOTE = (
    "Candidates rank existing release terms by deterministic token overlap and "
    "family anchors. They are curation aids only: no label is resolved, no "
    "term-* identifier is assigned, and the pinned bridge bytes are unchanged."
)

# Structural qualifiers name an index within a GNN model, not a concept.
_STRUCTURAL_TOKENS = frozenset({"factor", "modality"})

# Ordered rules: the first family with any token set contained in a label's
# tokens wins. Anchors are existing release-v5 term labels; an anchor absent
# from the supplied bridge is skipped, never invented.
ALIGNMENT_FAMILIES: Tuple[
    Tuple[str, Tuple[FrozenSet[str], ...], Tuple[str, ...]], ...
] = (
    (
        "likelihood_mapping",
        (
            frozenset({"likelihood"}),
            frozenset({"observation", "matrix"}),
            frozenset({"recognition"}),
        ),
        ("Likelihood", "Recognition Model", "Generative Model", "Observation"),
    ),
    (
        "state_transition",
        (
            frozenset({"transition"}),
            frozenset({"next", "hidden", "state"}),
            frozenset({"control", "input"}),
        ),
        ("transition", "Hidden State", "State space", "Control (states)"),
    ),
    (
        "preference",
        (frozenset({"preference"}), frozenset({"goal"})),
        ("Preference", "Pragmatic Value", "Reward"),
    ),
    (
        "policy_action",
        (frozenset({"policy"}), frozenset({"action"}), frozenset({"habit"})),
        (
            "Policy",
            "Policy prior",
            "Policy posterior",
            "Action",
            "Habit learning/formation",
            "Expected Free Energy",
        ),
    ),
    (
        "control_constraint",
        (frozenset({"constraint"}), frozenset({"control", "variance"})),
        ("constraint", "Control (states)", "Variance"),
    ),
    (
        "precision_parameter",
        (
            frozenset({"beta"}),
            frozenset({"gamma"}),
            frozenset({"precision"}),
            frozenset({"temperature"}),
        ),
        ("Precision", "Uncertainty", "parameter"),
    ),
    (
        "prior_posterior_belief",
        (
            frozenset({"prior"}),
            frozenset({"posterior"}),
            frozenset({"belief"}),
            frozenset({"initial", "state"}),
        ),
        ("Prior", "Posterior", "Belief", "Empirical prior"),
    ),
    (
        "state_or_observation",
        (
            frozenset({"hidden", "state"}),
            frozenset({"observable", "state"}),
            frozenset({"observation"}),
        ),
        ("Hidden State", "Observation", "Sensory observation", "State"),
    ),
    (
        "temporal_structure",
        (
            frozenset({"time"}),
            frozenset({"trajectory"}),
            frozenset({"iteration"}),
        ),
        ("time", "trajectory", "Temporal Depth"),
    ),
    (
        "population",
        (frozenset({"agent"}),),
        ("Agent", "population", "Swarm"),
    ),
)


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def alignment_tokens(label: str) -> Tuple[str, ...]:
    """Split a CamelCase/punctuated label into casefolded singular word tokens."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", label)
    words = re.findall(r"[a-z]+|[0-9]+", spaced.casefold())
    return tuple(_singular(word) for word in words)


def _label_structure(label: str) -> Tuple[Tuple[str, ...], Dict[str, int]]:
    """Return conceptual tokens and structural qualifiers such as ``factor: 1``."""
    tokens = alignment_tokens(label)
    qualifiers: Dict[str, int] = {}
    concept = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if (
            token in _STRUCTURAL_TOKENS
            and index + 1 < len(tokens)
            and tokens[index + 1].isdigit()
        ):
            qualifiers[token] = int(tokens[index + 1])
            index += 2
            continue
        if token.isdigit():
            qualifiers["index"] = int(token)
        elif token not in _STRUCTURAL_TOKENS:
            concept.append(token)
        index += 1
    return tuple(concept), qualifiers


def classify_declared_label(label: str) -> str:
    """Return the deterministic semantic family of a declared GNN label."""
    return _concept_family(_label_structure(label)[0])


def _concept_family(tokens: Tuple[str, ...]) -> str:
    concept = frozenset(tokens)
    for family, rules, _anchors in ALIGNMENT_FAMILIES:
        if any(rule <= concept for rule in rules):
            return family
    return ALIGNMENT_UNCLASSIFIED


def _term_rows(bridge: Dict[str, Any]) -> list[Tuple[str, str, FrozenSet[str]]]:
    """Return ``(label, term id, tokens)`` for every published ``term-*`` row."""
    rows = []
    for label, entry in _mapping(bridge.get("terms")).items():
        identifier = _mapping(entry).get("id")
        if _is_nonempty_str(identifier) and str(identifier).startswith(
            RESOLVED_ID_PREFIX
        ):
            rows.append(
                (str(label), str(identifier), frozenset(alignment_tokens(label)))
            )
    return sorted(rows)


def _rank_candidates(
    concept: Tuple[str, ...],
    family: str,
    terms: list[Tuple[str, str, FrozenSet[str]]],
    limit: int,
) -> list[Dict[str, Any]]:
    anchors = next(
        (set(anchor) for name, _rules, anchor in ALIGNMENT_FAMILIES if name == family),
        set(),
    )
    wanted = frozenset(concept)
    ranked: list[Dict[str, Any]] = []
    for label, identifier, tokens in terms:
        anchored = label in anchors
        # A family anchor can score without any shared words. All other
        # disjoint pairs score exactly zero, so skip their set arithmetic.
        if not anchored and wanted.isdisjoint(tokens):
            continue
        shared = wanted & tokens
        overlap = len(shared) / len(wanted | tokens) if shared else 0.0
        score = round(overlap + (ALIGNMENT_ANCHOR_BONUS if anchored else 0.0), 6)
        if score <= 0:
            continue
        ranked.append(
            {
                "term_id": identifier,
                "ontology_term": label,
                "score": score,
                "matched_tokens": sorted(shared),
                "basis": [
                    name
                    for name, present in (
                        ("family_anchor", anchored),
                        ("token_overlap", bool(shared)),
                    )
                    if present
                ],
                "candidate_only": True,
            }
        )
    ranked.sort(key=lambda row: (-row["score"], row["ontology_term"]))
    return ranked[:limit]


def _alignment_bridge(
    bridge: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if bridge is not None:
        return bridge, {"origin": "caller", "sha256": None}
    return load_ontology_bridge(), {
        "origin": "pinned_copy",
        "sha256": sha256_file(ontology_bridge_path()),
    }


def suggest_declared_label_alignments(
    bridge: Optional[Dict[str, Any]] = None,
    *,
    labels: Optional[Iterable[str]] = None,
    limit: int = ALIGNMENT_DEFAULT_LIMIT,
) -> Dict[str, Any]:
    """Classify unresolved declared labels and rank candidate release terms.

    Every unresolved label keeps ``status="unresolved"`` and ``term_id=None``.
    Candidate ``term-*`` identifiers are copied verbatim from the bridge's
    ``terms`` block and marked ``candidate_only``; ``obo:ACTO_*`` /
    ``obo:TEMP_*`` metadata is never read or emitted. ``labels`` restricts the
    report to those declared labels (others report their own status without
    candidates). Output is deterministic for a given bridge document.
    """
    report, _, _ = _alignment_report(bridge, labels, limit)
    return report


def _alignment_report(
    bridge: Optional[Dict[str, Any]], labels: Optional[Iterable[str]], limit: int
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """Return suggestions and the declared rows and term count used to build them."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    document, origin = _alignment_bridge(bridge)
    index = declared_label_index(document)
    declared = _mapping(document.get("declared"))
    selected = (
        sorted(
            str(label)
            for label, entry in declared.items()
            if _mapping(entry).get("status") == DECLARED_STATUS_UNRESOLVED
        )
        if labels is None
        else list(dict.fromkeys(labels))
    )
    terms = _term_rows(document)
    rows = []
    for label in selected:
        resolution = resolve_declared_label(label, index)
        concept, qualifiers = _label_structure(label)
        family = _concept_family(concept)
        unresolved = resolution.status == DECLARED_STATUS_UNRESOLVED
        rows.append(
            {
                "label": label,
                "status": resolution.status,
                "term_id": resolution.identifier,
                "family": family,
                "concept_tokens": list(concept),
                "structural_qualifiers": qualifiers,
                "candidates": _rank_candidates(concept, family, terms, limit)
                if unresolved
                else [],
            }
        )
    release = _mapping(document.get("release"))
    report = {
        "schema": ALIGNMENT_DIAGNOSTICS_SCHEMA,
        "bridge_schema": document.get("schema"),
        "release": release.get("version"),
        "bridge": origin,
        "candidate_only": True,
        "limit": limit,
        "note": ALIGNMENT_NOTE,
        "labels": rows,
    }
    return report, declared, len(terms)


def summarize_ontology_coverage(
    bridge: Optional[Dict[str, Any]] = None,
    *,
    limit: int = ALIGNMENT_DEFAULT_LIMIT,
) -> Dict[str, Any]:
    """Summarize declared-label coverage and unresolved family structure.

    Resolved identifiers come only from the bridge's ``declared`` block. The
    unresolved section counts labels per family and how many have at least one
    candidate; candidates never count as coverage.
    """
    suggestions, declared, term_count = _alignment_report(bridge, None, limit)
    resolved = {
        str(label): str(_mapping(entry).get("id"))
        for label, entry in sorted(declared.items())
        if _mapping(entry).get("status") == DECLARED_STATUS_RESOLVED
    }
    families: Dict[str, list[str]] = {}
    for row in suggestions["labels"]:
        families.setdefault(row["family"], []).append(row["label"])
    with_candidates = sum(1 for row in suggestions["labels"] if row["candidates"])
    total = len(declared)
    return {
        "schema": ALIGNMENT_DIAGNOSTICS_SCHEMA,
        "bridge_schema": suggestions["bridge_schema"],
        "release": suggestions["release"],
        "bridge": suggestions["bridge"],
        "declared_labels": total,
        "resolved_labels": len(resolved),
        "unresolved_labels": len(suggestions["labels"]),
        "terms": term_count,
        "resolved_fraction": round(len(resolved) / total, 6) if total else 0.0,
        "resolved": resolved,
        "unresolved_by_family": {key: families[key] for key in sorted(families)},
        "unresolved_with_candidates": with_candidates,
        "unresolved_without_candidates": len(suggestions["labels"]) - with_candidates,
        "candidate_only": True,
        "note": ALIGNMENT_NOTE,
    }


_INDEXED_SUFFIX_PATTERN = re.compile(r"(?:Factor|Modality)\d+$")
_CAMEL_BOUNDARY_PATTERN = re.compile(r"(?<!^)([A-Z])")


def _normalize_stem(label: str) -> str:
    spaced = _CAMEL_BOUNDARY_PATTERN.sub(r" \1", label)
    return re.sub(r"[^a-z0-9]+", " ", spaced.lower()).strip()


def resolve_indexed_stem_label(
    label: str,
    bridge: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, str]]:
    """Resolve an indexed ``*FactorN`` / ``*ModalityN`` label to its stem term.

    Returns a provenance-tagged mapping when stripping a trailing
    ``Factor<N>`` or ``Modality<N>`` suffix matches either a published ontology
    term (``match="indexed-term-stem"``) or an already-resolved declared label
    (``match="indexed-declared-stem"``). Exact pinned bridge counts are never
    mutated.
    """
    if not isinstance(label, str) or not label:
        return None
    document = load_ontology_bridge() if bridge is None else bridge
    declared = _mapping(document.get("declared"))
    existing = _mapping(declared.get(label))
    if existing.get("status") == DECLARED_STATUS_RESOLVED:
        return None
    stem = _INDEXED_SUFFIX_PATTERN.sub("", label)
    if not stem or stem == label:
        return None
    terms = _mapping(document.get("terms"))
    norm_terms = {
        _normalize_stem(str(name)): (str(name), _mapping(meta))
        for name, meta in terms.items()
    }
    target = norm_terms.get(_normalize_stem(stem))
    if target is not None:
        term_name, meta = target
        term_id = meta.get("id")
        if _is_nonempty_str(term_id):
            return {
                "label": label,
                "stem": stem,
                "status": "indexed_stem_match",
                "match": "indexed-term-stem",
                "id": str(term_id),
                "ontologyTerm": term_name,
            }
    stem_entry = _mapping(declared.get(stem))
    if stem_entry.get("status") == DECLARED_STATUS_RESOLVED and _is_nonempty_str(
        stem_entry.get("id")
    ):
        return {
            "label": label,
            "stem": stem,
            "status": "indexed_stem_match",
            "match": "indexed-declared-stem",
            "id": str(stem_entry["id"]),
            "ontologyTerm": str(stem_entry.get("ontologyTerm") or stem),
        }
    return None


def indexed_stem_coverage(bridge: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Summarize exact pinned matches plus derived indexed-stem matches.

    Keeps the pinned ``resolvedDeclaredLabels`` count separate from derived
    indexed ``Factor<N>`` / ``Modality<N>`` stem matches so provenance stays
    explicit.
    """
    document = load_ontology_bridge() if bridge is None else bridge
    declared = _mapping(document.get("declared"))
    exact_resolved = sum(
        1
        for entry in declared.values()
        if _mapping(entry).get("status") == DECLARED_STATUS_RESOLVED
    )
    stem_matches: Dict[str, Dict[str, str]] = {}
    for label in sorted(declared):
        resolved = resolve_indexed_stem_label(str(label), document)
        if resolved is not None:
            stem_matches[str(label)] = resolved
    total = len(declared)
    return {
        "declared_labels": total,
        "exact_resolved": exact_resolved,
        "indexed_stem_matches": len(stem_matches),
        "combined_resolved": exact_resolved + len(stem_matches),
        "remaining_unresolved": total - exact_resolved - len(stem_matches),
        "matches": stem_matches,
    }
