"""Byte and ownership checks for one Step 11 result. No renderer is invoked."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Literal, Mapping

from gnn.frameworks import RENDER_FRAMEWORKS

RENDER_PROCESSING_SUMMARY_SCHEMA = "gnn.render_processing_summary/v1"
_Status = Literal["rendered", "unsupported", "failed"]

# Step 11 v1 requires explicit selection of experimental targets. The registry
# parity test keeps these receipt rules independent of the render package.
_V1_DEFAULT_FRAMEWORKS = tuple(
    name for name in RENDER_FRAMEWORKS if name not in {"cpomdp", "thrml"}
)


@dataclass(frozen=True)
class VerifiedRenderPair:
    """One source/framework decision, with all recorded outputs in producer order."""

    source: Path
    source_sha256: str
    framework: str
    run_id: str
    config_sha256: str
    status: _Status
    message: str
    output_files: tuple[Path, ...]


def render_config_sha256(configuration: Mapping[str, Any]) -> str:
    """Hash the effective Step 11 configuration exactly as the producer does."""
    encoded = json.dumps(dict(configuration), sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _render_totals(merged: dict[str, Any]) -> dict[str, Any]:
    """Recount file and framework results for both publication and verification."""
    successful = attempts = rendered = 0
    unsupported_files = 0
    failed: list[dict[str, str]] = []
    unsupported: list[dict[str, str]] = []
    for source, record in merged.items():
        file_success = bool(record.get("overall_success", record.get("success", False)))
        successful += file_success
        if not file_success and record.get("unsupported"):
            unsupported_files += 1
        framework_results = record.get("framework_results", {})
        if not isinstance(framework_results, dict):
            continue
        for framework, result in framework_results.items():
            if not isinstance(result, dict):
                continue
            refused = result.get("unsupported")
            if not refused:
                attempts += 1
                if result.get("success"):
                    rendered += 1
                    continue
            diagnostic = {
                "file": source,
                "framework": framework,
                "message": str(result.get("message", "")),
            }
            if refused:
                unsupported.append(diagnostic)
            else:
                failed.append(diagnostic)
    return {
        "total_files": len(merged),
        "successful_files": successful,
        # A refused file is not a failed file: keep the two populations separate so
        # "failed" always means something was attempted and did not work.
        "failed_files": len(merged) - successful - unsupported_files,
        "unsupported_files": unsupported_files,
        "total_framework_attempts": attempts,
        "successful_framework_renderings": rendered,
        # Refusals are counted separately and stay in the denominator, so
        # corpus coverage can never read as full coverage of the corpus.
        "total_framework_renderings": attempts + len(unsupported),
        "unsupported_framework_count": len(unsupported),
        "framework_success_rate": rendered / attempts * 100 if attempts else 0,
        "framework_coverage_rate": (
            rendered / (attempts + len(unsupported)) * 100
            if attempts + len(unsupported)
            else 0
        ),
        "failed_framework_renderings": failed,
        "unsupported_framework_renderings": unsupported,
    }


def _check_summary(summary: dict[str, Any]) -> None:
    """Reject malformed envelopes and aggregates inconsistent with the rows."""
    if (
        not isinstance(summary, dict)
        or summary.get("schema") != RENDER_PROCESSING_SUMMARY_SCHEMA
    ):
        raise ValueError("Unversioned or unsupported Step 11 schema")
    rows = summary["file_results"]
    config = summary["configuration"]
    if (
        not isinstance(summary["timestamp"], str)
        or not summary["timestamp"]
        or summary["processing_type"]
        not in ("POMDP-aware rendering", "Basic rendering")
        or not Path(summary["target_directory"]).is_absolute()
        or not isinstance(rows, dict)
        or not isinstance(config, dict)
        or not isinstance(config["options"], dict)
        or not all(
            isinstance(config[name], bool)
            for name in (
                "verbose",
                "strict_validation",
                "strict_framework_success",
                "pomdp_processing_available",
            )
        )
    ):
        raise ValueError("Invalid Step 11 render receipt")
    if "parsed_model_schema" in summary:
        from gnn.pipeline.parse_receipt import PARSED_MODEL_SCHEMA

        if summary["parsed_model_schema"] != PARSED_MODEL_SCHEMA:
            raise ValueError("Unknown Step 3 handoff schema")
    for source, row in rows.items():
        outcomes = row.get("framework_results", {})
        success = row.get("overall_success", row.get("success"))
        if (
            not Path(source).is_absolute()
            or not isinstance(outcomes, dict)
            or not isinstance(success, bool)
            or row.get("success", success) is not success
            or not isinstance(row.get("unsupported", False), bool)
            or (row.get("unsupported") and success)
            or (outcomes and "overall_success" not in row)
        ):
            raise ValueError("Invalid render file outcome")
        for name, pair in outcomes.items():
            if name not in RENDER_FRAMEWORKS:
                raise ValueError("Unknown render framework")
            _status(pair)
    for name, expected in _render_totals(rows).items():
        actual = summary[name]
        if isinstance(expected, list):
            # JSON object order does not determine the order of the diagnostics.
            if not isinstance(actual, list) or _diagnostics(actual) != _diagnostics(
                expected
            ):
                raise ValueError(f"Inconsistent render diagnostics: {name}")
        elif isinstance(actual, bool) or actual != expected:
            raise ValueError(f"Inconsistent render total: {name}")


def _diagnostics(rows: list[dict[str, str]]) -> list[tuple[str, str, str]]:
    return sorted((row["file"], row["framework"], row["message"]) for row in rows)


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Avoid silently replacing one source, framework or identity with another."""
    mapping = dict(items)
    if len(items) != len(mapping):
        raise ValueError("Duplicate render receipt key")
    return mapping


def _digest(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _status(pair: dict[str, Any]) -> _Status:
    success, refused = pair["success"], pair.get("unsupported", False)
    if (
        not isinstance(success, bool)
        or not isinstance(refused, bool)
        or (success and refused)
        or not isinstance(pair["message"], str)
        or (refused and not pair["message"])
    ):
        raise ValueError("Invalid framework outcome")
    status: _Status = "rendered" if success else "unsupported" if refused else "failed"
    if pair.get("status", status) != status:
        raise ValueError("Contradictory framework status")
    return status


def _portable_key(name: str) -> str:
    """Compare ownership using Step 3's portable model_artifact_stems rule."""
    return unicodedata.normalize("NFC", name).casefold()


def _ambiguous_render_pairs(rows: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Find all pairs sharing a model directory or a declared output."""
    stems = {source: _portable_key(Path(source).stem) for source in rows}
    counts = Counter(stems.values())
    owners: dict[str, tuple[str, str]] = {}
    ambiguous: set[tuple[str, str]] = set()
    for source, row in rows.items():
        shared = counts[stems[source]] > 1
        for name, pair in row.get("framework_results", {}).items():
            owner = (source, name)
            if shared:
                ambiguous.add(owner)
            declared = pair.get("output_files", pair.get("generated_files", []))
            identities = (item["path"] for item in pair.get("artifact_identities", []))
            # The writer lists each file in both inventories. Normalize each
            # spelling once per pair, retaining any extra claims in either list.
            for path in dict.fromkeys(chain(declared, identities)):
                previous = owners.setdefault(
                    _portable_key(str(Path(path).absolute())), owner
                )
                if previous != owner:
                    ambiguous.update((previous, owner))
    return ambiguous


def _check_directory(record: dict[str, Any], key: str, expected: Path) -> None:
    """Check an optional recorded directory even for a refusal or file failure."""
    if key not in record:
        return
    value = record[key]
    if not isinstance(value, str) or not value or Path(value).absolute() != expected:
        raise ValueError(f"Inconsistent render directory: {key}")


def _model_directory(root: Path, staged: Path, row: dict[str, Any]) -> Path:
    """Require the recorded directory to match the Step 11 input stem."""
    directory = root / staged.stem
    if staged.stem in ("", ".", ".."):
        raise ValueError("Inconsistent model output directory")
    for key in ("base_output_dir", "output_directory"):
        _check_directory(row, key, directory)
    return directory


def _v1_primary_suffix(framework: str) -> str:
    """Stan records a Python driver as primary and its program alongside it."""
    return ".jl" if framework in {"rxinfer", "activeinference_jl"} else ".py"


def _verified_outcome(
    pair: dict[str, Any], directory: Path, framework: str
) -> tuple[_Status, tuple[Path, ...]]:
    """Check the declared inventory as a whole, including non-executable files."""
    status = _status(pair)
    _check_directory(pair, "output_directory", directory)
    identities = pair["artifact_identities"]
    if not isinstance(identities, list) or ("generated_files" in pair) == (
        "output_files" in pair
    ):
        raise ValueError("Missing or ambiguous artifact inventory")
    if status != "rendered":
        if identities or pair.get("output_files", pair.get("generated_files")) != []:
            raise ValueError("A refusal or failure cannot supply outputs")
        return status, ()

    outputs = pair.get("output_files")
    if not isinstance(outputs, list) or not outputs or len(outputs) != len(identities):
        raise ValueError("Missing or incomplete output proof")
    paths = tuple(Path(name).absolute() for name in outputs)
    by_path = {entry["path"]: entry["sha256"] for entry in identities}
    if (
        len(set(paths)) != len(paths)
        or set(by_path) != {str(path) for path in paths}
        or directory.resolve() != directory
        or any(path.parent != directory for path in paths)
    ):
        raise ValueError("Duplicate, misplaced or mismatched render artifact")

    # Step 11 records the Stan driver AND program. PyMDP can also report
    # metadata. Other backends report one primary file, even when they write
    # auxiliary documentation or logs in the same directory.
    extension = _v1_primary_suffix(framework)
    primary = [path for path in paths if path.suffix == extension]
    if len(primary) != 1:
        raise ValueError("Expected one primary render artifact")
    expected = set(primary)
    if framework == "stan":
        expected.add(primary[0].with_suffix(".stan"))
    if framework == "pymdp":
        metadata = primary[0].with_suffix(".metadata.json")
        if metadata.exists():
            expected.add(metadata)
    if set(paths) != expected:
        raise ValueError("Incomplete or unexpected render companions")
    for path in paths:
        if _digest(path) != by_path[str(path)]:
            raise ValueError(f"Render artifact content changed: {path}")
    return status, paths


def _matches_relative(source: Path, name: str) -> bool:
    """Check a projected relative name against the original absolute source."""
    path = Path(name)
    return (
        bool(path.parts)
        and not path.is_absolute()
        and path.as_posix() == name
        and ".." not in path.parts
        and source.parts[-len(path.parts) :] == path.parts
    )


def _standalone_stem(source: Path, relative: str, stem: str) -> bool:
    """Recognize Step 3's model_artifact_stems without rediscovering its inputs."""
    if stem == source.stem:
        return True
    label = re.sub(r"[^A-Za-z0-9_-]", "_", source.stem)[:48]
    digest = hashlib.sha256(relative.encode()).hexdigest()[:12]
    # A source already named like the disambiguated stem reserves that name.
    return re.fullmatch(rf"{label}-{digest}(?:-[1-9][0-9]*)?", stem) is not None


def _check_render_row(
    summary: dict[str, Any],
    row: dict[str, Any],
    source: Path,
    digest: str,
    *,
    model: dict[str, Any] | None = None,
) -> None:
    """Check a file's source and optional Step 3 admission before use or carry."""
    provenance: dict[str, Any] = {"source_path": str(source), "source_sha256": digest}
    if model is not None:
        provenance.update(
            model_id=model["model_id"], source_relative_path=model["relative_path"]
        )
        if any(row[k] != v for k, v in provenance.items()) or (
            3 in model["steps"] and "parsed_input" not in row
        ):
            raise ValueError("Unverified staged source")
    elif any(
        key in row
        for key in ("model_id", "source_path", "source_relative_path", "source_sha256")
    ):
        raise ValueError("Unexpected staged provenance")

    pairs = row.get("framework_results", {})
    generated = row.get("generated_files", [])
    if (
        not isinstance(row.get("handoff_refused", False), bool)
        or not isinstance(row.get("validation_failed_strict", False), bool)
        or not isinstance(row.get("error", ""), str)
        or not isinstance(generated, list)
        or not all(isinstance(name, str) and name for name in generated)
        or len(set(generated)) != len(generated)
    ):
        raise ValueError("Invalid file diagnostics")
    if pairs:
        # Timed and basic rendering require a success. POMDP rendering requires
        # every attempted framework to succeed, excluding refusals. The two
        # policies can disagree on partial and entirely refused files.
        any_rendered = any(p["success"] for p in pairs.values())
        all_attempts_succeeded = all(
            p["success"] or p.get("unsupported", False) for p in pairs.values()
        )
        if (
            row["overall_success"] not in (any_rendered, all_attempts_succeeded)
            or row.get("handoff_refused")
            or row.get("validation_failed_strict")
            or "error" in row
            or (
                row.get("unsupported")
                and not all(p.get("unsupported") for p in pairs.values())
            )
        ):
            raise ValueError("Framework results contradict the file disposition")
    elif (
        row.get("overall_success", row.get("success")) is not False
        or generated
        or not (
            isinstance(row.get("error"), str)
            or (
                row.get("success") is False
                and isinstance(row.get("message"), str)
                and "generated_files" in row
            )
        )
    ):
        raise ValueError("Missing framework results or file failure")

    if "parsed_input" in row:
        parsed = row["parsed_input"]
        relative = parsed["source_relative_path"]
        stem = parsed["artifact_stem"]
        if (
            parsed["schema"] != summary["parsed_model_schema"]
            or parsed["run_id"] != summary.get("run_id")
            or parsed["model_id"] != row.get("model_id")
            or not _matches_relative(source, relative)
            or (
                stem != model["artifact_stem"]
                if model is not None
                else not _standalone_stem(source, relative, stem)
            )
            or any(parsed[k] != v for k, v in provenance.items())
            or not re.fullmatch("[0-9a-f]{64}", parsed["parsed_model_sha256"])
        ):
            raise ValueError("Inconsistent Step 3 handoff")


def _source_record(
    summary: dict[str, Any], source: Path, digest: str, run_id: str
) -> tuple[Path, dict[str, Any]]:
    """Join a caller's original source to its standalone or staged Step 11 key."""
    rows = summary["file_results"]
    staged = source
    model = None
    if "model_selection" in summary or "run_id" in summary:
        models = summary["model_selection"]
        if summary["run_id"] != run_id or not isinstance(models, list):
            raise ValueError("Wrong render selection run")
        matches = [m for m in models if m["source_path"] == str(source)]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous selected source")
        model = matches[0]
        stem = model["artifact_stem"]
        if (
            stem in ("", ".", "..")
            or Path(stem).name != stem
            or not isinstance(model["model_id"], str)
            or not model["model_id"]
            or model["sha256"] != digest
            or not isinstance(model["steps"], list)
            or 11 not in model["steps"]
            or not _matches_relative(source, model["relative_path"])
            or sum(m["model_id"] == model["model_id"] for m in models) != 1
            or sum(m["artifact_stem"] == stem for m in models) != 1
        ):
            raise ValueError("Inconsistent selected source identity")
        staged = Path(summary["target_directory"]) / f"{stem}{source.suffix}"
    if (
        str(staged) not in rows
        or sum(
            r.get("source_identity", {}).get("path") == str(staged)
            for r in rows.values()
        )
        != 1
        or staged.resolve() != staged
        or (staged != source and _digest(staged) != digest)
    ):
        raise ValueError("Missing, ambiguous or changed render source")
    row = rows[str(staged)]
    if (
        row["source_identity"]["path"] != str(staged)
        or row["source_identity"]["sha256"] != digest
    ):
        raise ValueError("Unverified render source")
    _check_render_row(summary, row, source, digest, model=model)
    return staged, row


def _check_configuration(
    summary: dict[str, Any], framework: str, run_id: str, config_sha256: str
) -> None:
    """Require the caller's independent expectations and the recorded options to agree."""
    _check_summary(summary)
    identity = summary["receipt_identity"]
    config = summary["configuration"]
    if (
        not isinstance(run_id, str)
        or not run_id
        or identity["run_id"] != run_id
        or identity["config_sha256"] != config_sha256
        or render_config_sha256(config) != config_sha256
    ):
        raise ValueError("Render schema, run or configuration mismatch")
    selected = config["frameworks"]
    if selected == "all":
        selected = list(_V1_DEFAULT_FRAMEWORKS)
    if (
        not isinstance(selected, list)
        or len(set(selected)) != len(selected)
        or any(name not in RENDER_FRAMEWORKS for name in selected)
        or framework not in selected
    ):
        raise ValueError("Framework not selected for this render")


def verify_render_pair(
    render_dir: Path,
    *,
    source: Path,
    framework: str,
    run_id: str,
    config_sha256: str,
    receipt_sha256: str | None = None,
) -> VerifiedRenderPair:
    """Verify one original source and framework against the current Step 11 receipt.

    Supply the expected run and effective configuration digest independently.
    Pass the raw receipt SHA-256 from a trusted inventory to pin the entire
    document against replacement. Without it, the receipt itself must be trusted.
    An aborted retry can leave that snapshot in place. To verify a new attempt,
    require its own evidence of publication before using its digest.
    A verified refusal or failure has no outputs. Missing, stale, contradictory
    or unversioned evidence raises ValueError. No directories or history are scanned.
    """
    try:
        root = render_dir.resolve(strict=True)
        receipt = root / "render_processing_summary.json"
        if receipt.is_symlink() or not receipt.is_file():
            raise ValueError("Missing current render receipt")
        raw = receipt.read_bytes()
        if (
            receipt_sha256 is not None
            and hashlib.sha256(raw).hexdigest() != receipt_sha256
        ):
            raise ValueError("Render receipt differs from the trusted inventory")
        summary = json.loads(raw, object_pairs_hook=_unique_object)
        _check_configuration(summary, framework, run_id, config_sha256)
        original = source.resolve(strict=True)
        digest = _digest(original)
        staged, row = _source_record(summary, original, digest, run_id)
        pair = row["framework_results"][framework]
        model_dir = _model_directory(root, staged, row)
        status, outputs = _verified_outcome(pair, model_dir / framework, framework)
        if outputs and (str(staged), framework) in _ambiguous_render_pairs(
            summary["file_results"]
        ):
            raise ValueError("Ambiguous ownership of a render output")
        return VerifiedRenderPair(
            original,
            digest,
            framework,
            run_id,
            config_sha256,
            status,
            pair["message"],
            outputs,
        )
    except (OSError, AttributeError, TypeError, KeyError) as exc:
        raise ValueError(f"Incomplete render evidence for {framework}: {exc}") from exc
