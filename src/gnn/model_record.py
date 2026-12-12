"""One versioned JSON record per GNN model, for downstream consumers.

A consumer that reads GNN models out of process needs the same handful of
facts every time: what the parser saw, what the headless extractor produced,
how GNN classifies the model, and whether the model passes GNN's two
validation gates. Composing those surfaces by hand drifts (which gate, which
error ordering, which non-deterministic fields to drop), so this module
composes them once and returns a record with a stable schema
(:data:`RECORD_SCHEMA`).

Composed surfaces:

* ``gnn.parsers.markdown_parser.MarkdownGNNParser`` — variables (with the
  verbatim ``[...]`` declaration text), connections, parameters, ontology
  annotations and every section the structured fields do not carry, verbatim;
* ``gnn.extract.pomdp_extractor.extract_pomdp_from_file`` — the extraction
  payload (schema 1.x) with its collected errors;
* ``gnn.extract.model_kinds.model_kinds_from_extraction`` — GNN's model-kind
  set (stdlib-only; no NumPy);
* ``gnn.parsers.basic.validate_gnn_syntax`` — the normative required-section
  gate (the gate ``gnn.importers`` conformance applies);
* ``gnn.type_checker.GNNTypeChecker.validate_content`` — the type checker;
* ``gnn.ontology.bridge`` — resolution of annotation labels against the
  pinned Active Inference Ontology release (``null`` when unavailable).

A model is ``compliant`` only when both gates pass: the type checker alone
accepts a file with only ``ModelName`` and ``StateSpaceBlock``, and the parser
and extractor alone accept files that lack required sections.

The record is deterministic for a given file and GNN revision: parser
timestamps, UUIDs and checksums are not copied, and gate messages are sorted.

Usage::

    python -m gnn.model_record FILE [--compact]

prints the record on stdout (anything GNN prints while reading goes to
stderr) and exits 0 when the model is compliant, 1 otherwise. A file that
cannot be read is reported as ``{"status": "error", "error": {...}}``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
from importlib import metadata
from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    "RECORD_SCHEMA",
    "STRUCTURED_SECTIONS",
    "gnn_identity",
    "model_record_schema",
    "read_model",
    "main",
]

RECORD_SCHEMA = "gnn-model-record/v1"
DISTRIBUTION = "generalized-notation-notation"

# Sections carried by the record's structured fields. Every other section
# (Equations, Time, Footer, Signature and custom extension sections) is kept
# verbatim under ``model.sections``.
STRUCTURED_SECTIONS = frozenset(
    {
        "GNNSection",
        "GNNVersionAndFlags",
        "ModelName",
        "ModelAnnotation",
        "StateSpaceBlock",
        "Connections",
        "InitialParameterization",
        "ActInfOntologyAnnotation",
        "ModelParameters",
    }
)


def model_record_schema() -> Dict[str, Any]:
    """Load the packaged draft 2020-12 JSON Schema for a readable model record."""
    resource = files("gnn.schemas").joinpath("model_record.schema.json")
    schema: Dict[str, Any] = json.loads(resource.read_text(encoding="utf-8"))
    return schema


def gnn_identity() -> Dict[str, Optional[str]]:
    """Installed GNN version and, for a VCS install, its source commit."""
    import gnn

    identity: Dict[str, Optional[str]] = {"version": gnn.__version__, "commit": None}
    try:
        dist = metadata.distribution(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return identity
    # A source checkout on PYTHONPATH may shadow another installed build.
    # Only attribute its VCS identity when that distribution owns this reader.
    installed_reader = Path(str(dist.locate_file("gnn/model_record.py"))).resolve()
    if installed_reader == Path(__file__).resolve():
        identity["version"] = dist.version
        if dist.version == gnn.__version__:
            identity["commit"] = _origin_commit(dist)
    return identity


def _origin_commit(dist: metadata.Distribution) -> Optional[str]:
    from gnn.importers import UPSTREAM_REPOSITORY, _json_object, _normalize_repository

    try:
        raw = dist.read_text("direct_url.json")
        origin = json.loads(raw, object_pairs_hook=_json_object) if raw else None
    except (ValueError, OSError):
        return None
    if not isinstance(origin, dict) or (
        _normalize_repository(origin.get("url"), allow_bare=False)
        != UPSTREAM_REPOSITORY
    ):
        return None
    vcs = origin.get("vcs_info")
    if not isinstance(vcs, dict) or vcs.get("vcs") != "git":
        return None
    commit = vcs.get("commit_id")
    return (
        commit
        if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)
        else None
    )


def declaration_brackets(state_space_block: str, name: str) -> Optional[str]:
    """Return the verbatim ``[...]`` text of ``name``'s declaration, if any."""
    for line in state_space_block.splitlines():
        stripped = line.strip()
        if not stripped.startswith(name + "["):
            continue
        depth = 0
        for index in range(len(name), len(stripped)):
            char = stripped[index]
            depth += char == "["
            depth -= char == "]"
            if depth == 0:
                return stripped[len(name) + 1 : index]
    return None


def _json_value(value: Any) -> Any:
    """Return ``value`` when it is strict JSON, else its ``repr``."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return repr(value)
    return value


def _model_view(representation: Mapping[str, Any]) -> Dict[str, Any]:
    """Project the parser's representation onto the record's model fields."""
    raw: Mapping[str, str] = representation.get("raw_sections") or {}
    block = raw.get("StateSpaceBlock", "")
    return {
        "name": representation.get("model_name"),
        "annotation": representation.get("annotation"),
        "gnn_section": raw.get("GNNSection"),
        "version_flags": raw.get("GNNVersionAndFlags"),
        "variables": [
            {
                "name": var["name"],
                "var_type": var.get("var_type"),
                "dimensions": var.get("dimensions"),
                "data_type": var.get("data_type"),
                "description": var.get("description"),
                "declaration": declaration_brackets(block, var["name"]),
            }
            for var in representation.get("variables", [])
        ],
        "connections": [
            {
                "sources": list(conn.get("source_variables", [])),
                "targets": list(conn.get("target_variables", [])),
                "type": conn.get("connection_type"),
            }
            for conn in representation.get("connections", [])
        ],
        "ontology": {
            item["variable_name"]: item["ontology_term"]
            for item in representation.get("ontology_mappings", [])
        },
        "parameters": [
            {
                "name": param["name"],
                "value": _json_value(param.get("value")),
                "section": param.get("section"),
            }
            for param in representation.get("parameters", [])
        ],
        "sections": {key: raw[key] for key in raw if key not in STRUCTURED_SECTIONS},
        "section_order": list(raw),
    }


def _compliance(path: Path) -> Dict[str, Any]:
    from gnn.parsers.basic import validate_gnn_syntax

    valid, errors = validate_gnn_syntax(path)
    return {"valid": valid is True, "errors": sorted(str(e) for e in errors)}


def _typecheck(text: str, name: str) -> Dict[str, Any]:
    from gnn.type_checker import GNNTypeChecker

    result = GNNTypeChecker().validate_content(text, source_name=name)
    return {
        "valid": result.get("valid") is True,
        "errors": sorted(str(e) for e in result.get("errors") or []),
        "warnings": sorted(str(w) for w in result.get("warnings") or []),
    }


def _ontology_resolution(labels: Sequence[str]) -> Optional[Dict[str, Any]]:
    try:
        from gnn.ontology import bridge
    except ImportError:
        return None
    index, problem = bridge.pinned_declared_index()
    status = bridge.ontology_bridge_status()
    resolved: Dict[str, Dict[str, Optional[str]]] = {}
    for label in sorted(set(labels)):
        result = bridge.resolve_declared_label(label, index)
        resolved[label] = {
            "status": result.status,
            "identifier": result.identifier,
            "ontology_term": result.ontology_term,
        }
    return {
        "release": status.get("release"),
        "sha256": status.get("sha256"),
        "pin_commit": status.get("pin_commit"),
        "verified": bool(status.get("verified")),
        "problem": problem,
        "labels": resolved,
    }


def read_model(path: str | Path) -> Dict[str, Any]:
    """Read one GNN Markdown model into a :data:`RECORD_SCHEMA` record.

    Raises ``OSError`` for an unreadable file and ``UnicodeDecodeError`` for invalid
    UTF-8. Model validation problems are reported inside the record.
    """
    source = Path(path)
    data = source.read_bytes()
    text = data.decode("utf-8")
    record: Dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "gnn": gnn_identity(),
        "source": {
            "name": source.name,
            "bytes": len(data),
            "sha256": "sha256:" + hashlib.sha256(data).hexdigest(),
        },
    }

    from gnn.parsers.markdown_parser import MarkdownGNNParser

    parsed = MarkdownGNNParser().parse_file(str(source))
    record["parse"] = {
        "success": bool(parsed.success),
        "errors": [str(e) for e in parsed.errors],
        "warnings": [str(w) for w in parsed.warnings],
    }
    # ``ParseResult.model`` is annotated as always present but is ``None`` for
    # a result constructed without a model.
    representation: Optional[Any] = parsed.model
    record["model"] = (
        _model_view(representation.to_dict()) if representation is not None else None
    )

    from gnn.extract.model_kinds import model_kinds_from_extraction
    from gnn.extract.pomdp_extractor import extract_pomdp_from_file

    extraction: Optional[Dict[str, Any]] = None
    extraction_errors: List[str] = []
    try:
        state, problems = extract_pomdp_from_file(
            source, strict_validation=True, on_error="collect"
        )
    except (ValueError, TypeError, KeyError) as exc:
        extraction_errors.append(f"{type(exc).__name__}: {exc}")
    else:
        extraction_errors = [str(problem) for problem in problems or []]
        if state is not None:
            candidate = state.to_dict()
            try:
                json.dumps(candidate, allow_nan=False)
            except ValueError:
                # Keep the diagnostic and source. A partially usable kernel
                # with NaN or infinity cannot cross the JSON boundary.
                if not extraction_errors:
                    extraction_errors.append("[GNN-E007] Non-finite extraction value")
            else:
                extraction = candidate
    record["extraction"] = extraction
    record["extraction_errors"] = extraction_errors

    kinds: Optional[List[str]] = None
    kinds_error: Optional[str] = None
    if extraction is not None:
        try:
            kinds = sorted(
                kind.value for kind in model_kinds_from_extraction(extraction)
            )
        except (ValueError, TypeError) as exc:
            kinds_error = f"{type(exc).__name__}: {exc}"
    record["model_kinds"] = kinds
    record["model_kinds_error"] = kinds_error

    record["compliance"] = _compliance(source)
    record["typecheck"] = _typecheck(text, source.name)
    record["compliant"] = bool(
        record["compliance"]["valid"] and record["typecheck"]["valid"]
    )
    ontology = (record["model"] or {}).get("ontology") or {}
    record["ontology_resolution"] = _ontology_resolution(list(ontology.values()))
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: print one model record; exit 0 when compliant, 1 otherwise."""
    parser = argparse.ArgumentParser(
        prog="python -m gnn.model_record",
        description=f"Read a GNN Markdown model and print its {RECORD_SCHEMA} record.",
    )
    parser.add_argument("file", type=Path, help="GNN Markdown model")
    parser.add_argument(
        "--compact", action="store_true", help="print compact JSON on one line"
    )
    parser.add_argument(
        "--expected-version", help="require the exact distribution version"
    )
    parser.add_argument(
        "--expected-commit", help="require the exact installed Git revision"
    )
    args = parser.parse_args(argv)
    if (args.expected_version is None) != (args.expected_commit is None):
        parser.error("--expected-version and --expected-commit must be used together")
    if args.expected_commit is not None and not re.fullmatch(
        r"[0-9a-f]{40}", args.expected_commit
    ):
        parser.error("--expected-commit requires a full lowercase Git commit")

    out = sys.stdout
    payload: Dict[str, Any]
    with contextlib.redirect_stdout(sys.stderr):
        try:
            if args.expected_commit is not None and gnn_identity() != {
                "version": args.expected_version,
                "commit": args.expected_commit,
            }:
                payload = {
                    "status": "error",
                    "error": {
                        "type": "ReaderIdentityMismatch",
                        "message": "installed reader does not match the expected version and commit",
                    },
                }
            else:
                payload = read_model(args.file)
        except (OSError, UnicodeDecodeError) as exc:
            payload = {
                "status": "error",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
    indent = None if args.compact else 2
    separators = (",", ":") if args.compact else None
    out.write(
        json.dumps(
            payload,
            indent=indent,
            separators=separators,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    return 0 if payload.get("compliant") is True else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    sys.exit(main())
