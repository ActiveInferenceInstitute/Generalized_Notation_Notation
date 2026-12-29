#!/usr/bin/env python3
"""
Pipeline file-processing subcommand handlers: run, validate, parse,
extract, render, and graph.

Each handler receives the parsed argparse namespace and returns a process
exit code per the CLI contract (0 success, 1 error, 2 warnings). Extracted
from ``cli.__init__``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gnn.schemas.section_contract import SectionCompliance

from gnn.operations.commands import (
    EXTRACT_DEFECT_EMPTY_SKELETON,
    EXTRACT_DEFECT_ERROR_STATUS,
    build_parse_payload,
    extract_payload_defect,
    run_validation_checks,
    stage_render_input,
)

from .helpers import (
    EXIT_ERROR,
    EXIT_SUCCESS,
    EXIT_WARNING,
    _emit_json,
    _guard_input_file,
    _print_envelope,
    _print_extract_error,
    _render_yaml,
)

logger = logging.getLogger(__name__)


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute full pipeline."""
    try:
        from gnn.main import main as pipeline_main
        from gnn.pipeline.admission import validate_steps
        from gnn.pipeline.step_registry import get_llm_steps

        pipeline_argv = [
            "--target-dir",
            str(args.target_dir),
            "--output-dir",
            str(args.output_dir),
        ]
        if args.verbose:
            pipeline_argv.append("--verbose")
        if args.log_format == "json":
            pipeline_argv.extend(["--log-format", "json"])
        frameworks = getattr(args, "frameworks", None)
        if frameworks is not None:
            pipeline_argv.extend(["--frameworks", frameworks])
        for flag in ("strict", "parallel", "consolidated_steps"):
            if getattr(args, flag, False):
                pipeline_argv.append("--" + flag.replace("_", "-"))
        for name in ("file_workers", "step_workers"):
            value = getattr(args, name, None)
            if value is not None:
                from gnn.pipeline.admission import validate_worker_count

                validate_worker_count(value, field_name=name)
                pipeline_argv.extend(["--" + name.replace("_", "-"), str(value)])
        checked_skip = validate_steps(args.skip_steps, field_name="skip_steps")
        checked_only = validate_steps(
            getattr(args, "only_steps", None), field_name="steps", allow_empty=False
        )
        skipped_steps: set[int] = set(checked_skip or ())
        if args.skip_llm:
            skipped_steps.update(
                int(step.script_stem.partition("_")[0]) for step in get_llm_steps()
            )
        only_steps = set(checked_only or ())
        overlap = skipped_steps & only_steps
        if overlap:
            logger.error(
                "Steps cannot be both selected and skipped: %s", sorted(overlap)
            )
            return EXIT_ERROR
        if only_steps:
            pipeline_argv.extend(
                ["--only-steps", ",".join(str(step) for step in sorted(only_steps))]
            )
        if skipped_steps:
            pipeline_argv.extend(
                ["--skip-steps", ",".join(str(step) for step in sorted(skipped_steps))]
            )
        if getattr(args, "resume", False):
            return pipeline_main(argv=pipeline_argv, resume=True)
        return pipeline_main(argv=pipeline_argv)
    except ImportError as e:
        logger.error(f"Could not import pipeline: {e}")
        return EXIT_ERROR
    except Exception as e:
        logger.error("Pipeline execution failed: %s", e, exc_info=True)
        return EXIT_ERROR


def _cmd_validate(args: argparse.Namespace) -> int:
    """Validate a GNN file."""
    is_json = getattr(args, "json", False)
    if not _guard_input_file(args.file, json_output=is_json, command="validate"):
        return EXIT_ERROR

    content = args.file.read_text(encoding="utf-8")
    file_name = str(args.file)

    outcome = run_validation_checks(content, file_name)
    errors = outcome.errors
    variables = outcome.variables
    connections = outcome.connections
    semantic = outcome.semantic
    compliance = outcome.compliance.to_dict()

    # Output
    if errors:
        if is_json:
            _print_envelope(
                "warning" if not args.strict else "error",
                data={
                    "valid": False,
                    "semantic": semantic,
                    "compliance": compliance,
                    "errors": [
                        {
                            "code": e.code,
                            "message": e.message,
                            "line": e.line,
                            "file": e.file,
                        }
                        for e in errors
                    ],
                    "variables_count": len(variables),
                    "connections_count": len(connections),
                },
                error=f"{len(errors)} error(s) found",
                command="validate",
            )
        else:
            for e in errors:
                print(f"  {e}")
            _print_compliance(outcome.compliance)
            if args.strict:
                print(f"\n❌ {len(errors)} error(s) found")
            else:
                print(f"\n⚠️ {len(errors)} warning(s) — pass --strict to fail")
        if args.strict:
            return EXIT_ERROR
        return EXIT_WARNING
    else:
        if is_json:
            _print_envelope(
                "success",
                data={
                    "valid": True,
                    "semantic": semantic,
                    "compliance": compliance,
                    "file": file_name,
                    "variables_count": len(variables),
                    "connections_count": len(connections),
                },
                command="validate",
            )
        else:
            print(
                f"✅ {file_name}: valid ({len(variables)} variables, {len(connections)} connections)"
            )
            _print_compliance(outcome.compliance)
        return EXIT_SUCCESS


def _print_compliance(compliance: SectionCompliance) -> None:
    """Print the compliance-level sections a document lacks (nothing if none)."""
    if compliance.compliant:
        return
    missing = ", ".join(f"'## {section}'" for section in compliance.missing)
    print(f"  compliance: missing required section(s) {missing}")


def _cmd_parse(args: argparse.Namespace) -> int:
    """Parse a GNN file and output JSON, YAML, or a summary."""
    is_json = getattr(args, "json", False)
    if not _guard_input_file(args.file, json_output=is_json, command="parse"):
        return EXIT_ERROR

    result, parse_errors = build_parse_payload(args.file)
    variables_count = len(result["variables"])
    connections_count = len(result["connections"])
    metadata = result["metadata"]

    if is_json:
        _print_envelope(
            "warning" if parse_errors else "success",
            data=result,
            error=f"{len(parse_errors)} parse warning(s)" if parse_errors else None,
            command="parse",
        )
    elif args.format == "summary":
        print(f"File: {args.file.name}")
        print(f"Variables: {variables_count}")
        print(f"Connections: {connections_count}")
        if metadata:
            print(f"Metadata: {', '.join(metadata.keys())}")
    elif args.format == "yaml":
        yaml_text = _render_yaml(result)
        if yaml_text is None:
            # PyYAML is an optional dependency: degrade to JSON, never crash.
            logger.warning("PyYAML not installed; emitting JSON instead")
            _emit_json(result)
        else:
            print(yaml_text.rstrip("\n"))
    else:
        _emit_json(result)
    if parse_errors and not is_json:
        logger.warning("Parsed %s with %d warning(s)", args.file, len(parse_errors))
    return EXIT_WARNING if parse_errors else EXIT_SUCCESS


def _cmd_extract(args: argparse.Namespace) -> int:
    """Extract the POMDP state space from a GNN file and print JSON."""
    is_json = getattr(args, "json", False)
    file_name = str(args.file)
    if not args.file.is_file():
        logger.error("GNN file not found or not a regular file: %s", file_name)
        if is_json:
            _print_envelope(
                "error",
                error={
                    "code": "GNN-CLI-001",
                    "message": f"GNN file not found or not a regular file: {file_name}",
                },
                command="extract",
            )
        else:
            _print_extract_error(
                "GNN-CLI-001",
                f"GNN file not found or not a regular file: {file_name}",
            )
        return EXIT_ERROR

    try:
        from gnn.extract import extract_to_json
    except ImportError as exc:
        logger.error("POMDP extractor unavailable: %s", exc)
        if is_json:
            _print_envelope(
                "error",
                error={
                    "code": "GNN-CLI-002",
                    "message": f"extractor unavailable: {exc}",
                },
                command="extract",
            )
        else:
            _print_extract_error("GNN-CLI-002", f"extractor unavailable: {exc}")
        return EXIT_ERROR

    try:
        payload = extract_to_json(
            args.file, strict_validation=args.strict, compact=args.compact
        )
    except Exception as exc:  # contract is non-raising; guard anyway
        logger.error("POMDP extraction failed: %s", exc)
        if is_json:
            _print_envelope(
                "error",
                error={
                    "code": "GNN-CLI-003",
                    "message": f"extraction failed: {exc}",
                },
                command="extract",
            )
        else:
            _print_extract_error("GNN-CLI-003", f"extraction failed: {exc}")
        return EXIT_ERROR

    try:
        payload_obj: Any = json.loads(payload)
    except (TypeError, ValueError):
        payload_obj = None
    if is_json and payload_obj is None:
        logger.error("Extractor output was not valid JSON: %s", file_name)
        _print_envelope(
            "error",
            error={
                "code": "extract_error",
                "message": "extractor output was not valid JSON",
            },
            command="extract",
        )
        return EXIT_ERROR
    defect = extract_payload_defect(payload_obj)
    if defect == EXTRACT_DEFECT_ERROR_STATUS:
        if is_json:
            detail = payload_obj.get("error") if isinstance(payload_obj, dict) else None
            code = "extract_error"
            message = "extraction payload reported error status"
            if isinstance(detail, dict):
                code = str(detail.get("code", code))
                message = str(detail.get("message", message))
            _print_envelope(
                "error",
                error={"code": code, "message": message},
                command="extract",
            )
        else:
            print(payload)
        return EXIT_ERROR
    if defect == EXTRACT_DEFECT_EMPTY_SKELETON:
        # Lenient extraction fabricates a default skeleton for files with
        # no GNN state-space content at all; surface that as an error.
        message = f"no POMDP state-space content found in {file_name}"
        if is_json:
            _print_envelope(
                "error",
                error={"code": "GNN-E000", "message": message},
                command="extract",
            )
        else:
            _print_extract_error("GNN-E000", message)
        return EXIT_ERROR
    if is_json:
        _print_envelope("success", data=payload_obj, command="extract")
    else:
        print(payload)
    return EXIT_SUCCESS


def _cmd_render(args: argparse.Namespace) -> int:
    """Render one model and keep every path promised to the caller usable."""
    is_json = getattr(args, "json", False)
    if not args.file.is_file():
        logger.error("GNN file not found or not a regular file: %s", args.file)
        if is_json:
            _print_envelope(
                "error",
                error={
                    "code": "render_error",
                    "message": f"GNN file not found or not a regular file: {args.file}",
                },
                command="render",
            )
        return EXIT_ERROR

    from gnn.render.admission import validate_render_options

    framework = str(args.framework)
    options = json.loads(getattr(args, "options", "{}"))
    if not isinstance(options, dict):
        raise ValueError("--options requires a JSON object")
    options = validate_render_options(framework, options)
    source = args.file.read_bytes()
    source.decode("utf-8")
    if args.output is None:
        render_parent = Path("output") / "11_render_output" / args.file.stem
    else:
        render_parent = args.output if args.output.is_dir() else args.output.parent
    render_parent.mkdir(parents=True, exist_ok=True)
    # JSON exposes the current receipt, snapshot and original artifact.
    # Without -o the render directory itself is the requested result.
    retain = is_json or args.output is None
    prefix = "render-" if retain else "gnn-render-"
    with ExitStack() as cleanup:
        render_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=render_parent))
        cleanup.callback(shutil.rmtree, render_dir)
        artifact, inputs = _render_snapshot(
            args, framework, options, source, render_dir
        )
        if args.output is not None:
            _publish_render(artifact, args.output, render_dir, inputs)
        if retain:
            cleanup.pop_all()

    info: dict[str, Any] = {
        "file": str(args.file),
        "framework": framework,
        "output": str(args.output) if args.output is not None else None,
        "render_dir": str(render_dir),
        "artifact": str(artifact),
    }
    if is_json:
        _print_envelope("success", data=info, command="render")
    else:
        destination = args.output if args.output is not None else render_dir
        print(f"Rendered {args.file} → {framework}: {destination}")
    return EXIT_SUCCESS


def _render_snapshot(
    args: argparse.Namespace,
    framework: str,
    options: dict[str, Any],
    source: bytes,
    render_dir: Path,
) -> tuple[Path, tuple[Path, ...]]:
    """Return the verified current artifact and the original input paths."""
    from gnn.render import (
        find_render_artifact,
        process_render,
        render_processing_succeeded,
    )

    input_dir = render_dir / "input"
    inputs = stage_render_input(args.file, source, input_dir)
    ok = process_render(
        target_dir=input_dir,
        output_dir=render_dir,
        verbose=getattr(args, "verbose", False),
        frameworks=[framework],
        strict_validation=False,
        strict_framework_success=True,
        backend_options={framework: options},
    )

    if not render_processing_succeeded(ok):
        # A single-target render may have a typed capability refusal. Preserve
        # its explanation before releasing a failed invocation directory.
        message = f"Render failed for {args.file} using framework {framework}"
        summary = render_dir / "render_processing_summary.json"
        if summary.is_file():
            from gnn.render.processor.receipts import _load_prior_render_summary

            details = _load_prior_render_summary(summary).get(
                "unsupported_framework_renderings"
            )
            if isinstance(details, list) and len(details) == 1:
                refusal = details[0]
                if (
                    isinstance(refusal, dict)
                    and refusal.get("framework") == framework
                    and refusal.get("message")
                ):
                    message = str(refusal["message"])
        raise ValueError(message)

    artifact = find_render_artifact(render_dir, framework, require_current=True)
    if artifact is None:
        raise ValueError(f"Render completed but no {framework} artifact was found")
    return artifact, inputs


def _publish_render(
    artifact: Path, output: Path, render_dir: Path, inputs: tuple[Path, ...]
) -> None:
    """Publish the script last, retaining the table names embedded in it."""
    if output.is_dir():
        output = output / artifact.name
    if output.exists() and any(output.samefile(path) for path in inputs):
        raise ValueError(f"Render destination aliases a model input: {output}")
    staged = render_dir / ".publish"
    shutil.copy2(artifact, staged)
    with ExitStack() as rollback:
        for table in artifact.parent.glob("*.npy"):
            if not table.name.startswith(artifact.stem + "."):
                continue
            target = output.parent / table.name
            if (
                table.is_symlink()
                or not table.is_file()
                or target.is_symlink()
                or (target.exists() and not target.is_file())
                or target == output
            ):
                raise ValueError(f"Invalid render table destination: {target}")
            if target.exists():
                # Sharing identical, content-named tables is safe. Never
                # replace a different user file or invalidate an older script.
                with target.open("rb") as prior, table.open("rb") as current:
                    if (
                        hashlib.file_digest(prior, "sha256").digest()
                        != hashlib.file_digest(current, "sha256").digest()
                    ):
                        raise ValueError(f"Render table conflicts with {target}")
                continue
            with target.open("xb") as destination:
                rollback.callback(target.unlink, missing_ok=True)
                with table.open("rb") as original:
                    shutil.copyfileobj(original, destination)
        staged.replace(output)
        rollback.pop_all()


def _cmd_graph(args: argparse.Namespace) -> int:
    """Generate dependency graph from multi-model files."""
    is_json = getattr(args, "json", False)
    if not _guard_input_file(args.file, json_output=is_json, command="graph"):
        return EXIT_ERROR

    try:
        from gnn.multimodel.dep_graph import render_graph_from_file

        output = render_graph_from_file(str(args.file), output_format=args.format)
        if is_json:
            _print_envelope(
                "success",
                data={
                    "file": str(args.file),
                    "graph": output,
                    "format": args.format,
                },
                command="graph",
            )
        else:
            print(output)
    except ImportError as e:
        logger.error("Could not import graph generator: %s", e)
        if is_json:
            _print_envelope(
                "error",
                error=f"Could not import graph generator: {e}",
                command="graph",
            )
        return EXIT_ERROR
    return EXIT_SUCCESS
