"""Compare formal-exchange/v1 GNN declarations with the installed ontology pin.

Only the declared vocabulary, bridge identities and their provenance are
compared. The ontology producer owns validation of calculations and term cards.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, NoReturn

from . import bridge

_SCHEMA = "active-inference-ontology/formal-exchange/v1"
_MAX_BYTES = 256 * 1024
_SHA256 = r"[0-9a-f]{64}"
_TERM_ID = r"term-[a-z0-9]+(?:-[a-z0-9]+)*"


@dataclass(frozen=True, slots=True)
class LabelDifference:
    """Kind distinguishes an absent key from an explicit null."""

    label: str
    kind: Literal["missing", "unexpected", "changed"]
    pinned: str | None
    candidate: str | None


@dataclass(frozen=True, slots=True)
class ExchangeComparison:
    """Byte identities, label counts and sorted discrepancies for one input."""

    exchange_sha256: str
    declared_revision: str
    ontology_commit: str
    bridge_sha256: str
    vocabulary_sha256: str
    pinned_labels: int
    pinned_resolved: int
    candidate_labels: int
    candidate_resolved: int
    differences: tuple[LabelDifference, ...]
    provenance_mismatches: tuple[str, ...]

    @property
    def matches(self) -> bool:
        """Whether every label and every checked provenance field agrees."""
        return not self.differences and not self.provenance_mismatches


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key {name!r}")
        result[name] = value
    return result


def _reject_number(token: str) -> NoReturn:
    raise ValueError(f"invalid exchange number {token!r}")


def _object(value: Any, name: str, keys: set[str] | None = None) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or not value
        or (keys is not None and value.keys() != keys)
    ):
        raise ValueError(f"invalid or empty {name} object")
    return value


def _parse(data: bytes, name: str) -> dict[str, Any]:
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_number,
            parse_float=_reject_number,
        )
    except RecursionError as exc:
        raise ValueError(f"{name} nesting too deep") from exc
    return _object(value, name)


def _token(value: Any, pattern: str, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {name}")
    return value


def _candidate(data: bytes) -> dict[str, Any]:
    keys = {
        "schema",
        "owners_sha256",
        "gnn",
        "release",
        "terms",
        "convention",
        "examples",
    }
    doc = _object(_parse(data, "exchange"), "exchange", keys)
    if doc["schema"] != _SCHEMA:
        raise ValueError("unsupported formal exchange schema")
    for key in ("terms", "convention", "examples"):
        _object(doc[key], key)
    release = _object(doc["release"], "release", {"version", "label", "date"})
    _token(release["version"], r"v(?:0|[1-9][0-9]*)", "release.version")
    _token(release["label"], r".*\S.*", "release.label")
    date.fromisoformat(
        _token(release["date"], r"[0-9]{4}-[0-9]{2}-[0-9]{2}", "release.date")
    )
    for owner, digest in _object(doc["owners_sha256"], "owners_sha256").items():
        _token(owner, r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", "owner path")
        if {"..", "."}.intersection(owner.split("/")):
            raise ValueError("invalid owner path")
        _token(digest, _SHA256, f"owners_sha256.{owner}")
    gnn = _object(doc["gnn"], "gnn", {"declared", "revision", "vocabulary_sha256"})
    _token(gnn["revision"], r"[0-9a-f]{40}", "gnn.revision")
    _token(gnn["vocabulary_sha256"], _SHA256, "gnn.vocabulary_sha256")
    seen: set[str] = set()
    for label, ident in _object(gnn["declared"], "gnn.declared").items():
        _token(label, r"[A-Z][A-Za-z0-9]+", "declared label")
        if label.casefold() in seen:
            raise ValueError(f"duplicate case-folded label {label!r}")
        seen.add(label.casefold())
        if ident is not None:
            _token(ident, _TERM_ID, f"identifier for {label!r}")
    return doc


def _pinned_labels(
    snapshot: dict[str, Any], vocabulary: dict[str, Any]
) -> dict[str, str | None]:
    declared = _object(snapshot.get("declared"), "pinned declared")
    if declared.keys() != vocabulary.keys():
        raise ValueError("pinned labels disagree with the packaged declared vocabulary")
    terms = _object(snapshot.get("terms"), "pinned terms")
    labels: dict[str, str | None] = {}
    for label, raw in declared.items():
        entry = _object(raw, label)
        term = entry.get("ontologyTerm")
        if entry.get("status") == bridge.DECLARED_STATUS_RESOLVED:
            ident = _token(
                entry.get("id"), _TERM_ID, f"pinned identifier for {label!r}"
            )
            row = terms.get(term) if isinstance(term, str) else None
            if (
                not isinstance(row, dict)
                or row.get("id") != ident
                or row.get("status") != "published"
            ):
                raise ValueError(
                    f"pinned {label!r} does not identify its published term"
                )
            labels[label] = ident
        elif (
            entry.get("status") == bridge.DECLARED_STATUS_UNRESOLVED
            and "id" in entry
            and entry["id"] is None
            and term is None
        ):
            labels[label] = None
        else:
            raise ValueError(f"inconsistent pinned entry for {label!r}")
    return labels


def compare_exchange(path: Path) -> ExchangeComparison:
    """Check one UTF-8 file against the installed bridge and frozen survey.

    Raises OSError for file access errors and ValueError for invalid input or
    inconsistent package data. A valid but different map returns a report.
    """
    if not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError(f"exchange exceeds {_MAX_BYTES} bytes")
    doc = _candidate(raw)
    gnn = doc["gnn"]
    candidate = gnn["declared"]

    # Check fresh bytes even when a previous lookup populated the bridge cache.
    verified = bridge.verify_ontology_pin()
    if not verified["verified"]:
        raise ValueError("invalid ontology pin: " + ", ".join(verified["errors"]))
    pin = _parse(bridge.ontology_pin_path().read_bytes(), "ontology pin")
    if any(pin.get(k) != v for k, v in verified["pin"].items()):
        raise ValueError("ontology pin changed during verification")
    _token(pin["commit"], r"[0-9a-f]{40}", "ontology commit")
    copy = bridge.ontology_bridge_path().read_bytes()
    if sha256(copy).hexdigest() != pin["sha256"]:
        raise ValueError("bridge changed during verification")
    snapshot = _parse(copy, "pinned bridge")
    release = _object(snapshot.get("release"), "pinned release")
    if release.get("version") != pin["release"]:
        raise ValueError("pinned release disagrees with ontology pin")
    vocabulary = (bridge.ontology_dir() / "act_inf_ontology_terms.json").read_bytes()
    pinned = _pinned_labels(snapshot, _parse(vocabulary, "declared vocabulary"))
    vocabulary_sha256 = sha256(vocabulary).hexdigest()

    mismatches = []
    if doc["release"] != release:
        mismatches.append("release")
    if gnn["vocabulary_sha256"] != vocabulary_sha256:
        mismatches.append("gnn.vocabulary_sha256")
    for owner, key in (
        (pin["path"], "sha256"),
        ("ontology.source.json", "sourceSha256"),
        ("ontology.json", "exportSha256"),
    ):
        if doc["owners_sha256"].get(owner) != pin[key]:
            mismatches.append(f"owners_sha256.{owner}")
    differences = []
    for label in sorted(pinned.keys() | candidate.keys()):
        if label not in candidate:
            differences.append(LabelDifference(label, "missing", pinned[label], None))
        elif label not in pinned:
            differences.append(
                LabelDifference(label, "unexpected", None, candidate[label])
            )
        elif pinned[label] != candidate[label]:
            differences.append(
                LabelDifference(label, "changed", pinned[label], candidate[label])
            )
    return ExchangeComparison(
        exchange_sha256=sha256(raw).hexdigest(),
        declared_revision=gnn["revision"],
        ontology_commit=pin["commit"],
        bridge_sha256=pin["sha256"],
        vocabulary_sha256=vocabulary_sha256,
        pinned_labels=len(pinned),
        pinned_resolved=sum(v is not None for v in pinned.values()),
        candidate_labels=len(candidate),
        candidate_resolved=sum(v is not None for v in candidate.values()),
        differences=tuple(differences),
        provenance_mismatches=tuple(sorted(mismatches)),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Print JSON and exit 0 on agreement, 1 on drift, 2 on invalid input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="formal-exchange/v1 JSON file")
    args = parser.parse_args(argv)
    try:
        report = compare_exchange(args.path)
    except (OSError, ValueError) as exc:
        print(f"exchange error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {"matches": report.matches, **asdict(report)}, indent=2, sort_keys=True
        )
    )
    return 0 if report.matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
