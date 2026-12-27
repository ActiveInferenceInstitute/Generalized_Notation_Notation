#!/usr/bin/env python3
"""
GNN CLI — Unified command-line interface with subcommands.

Provides:
  gnn run        — Execute the full pipeline
  gnn validate   — Validate a GNN file
  gnn parse      — Parse and output JSON / YAML / summary
  gnn extract    — Extract POMDP state space as JSON
  gnn render     — Render a GNN file to a specific framework
  gnn report     — Generate pipeline report
  gnn replay     — Verify retained run evidence and replay its trace
  gnn capabilities — Formats, frameworks, model kinds and contract versions
  gnn reproduce  — Re-run from a previous run hash
  gnn preflight  — Run environment & config checks
  gnn health     — Show renderer & dependency status
  gnn serve      — Start long-running services (API surfaces or website)
  gnn templates  — Inspect maintained GNN templates
  gnn models     — Query and inspect the model registry
  gnn complexity — Static per-backend complexity bounds
  gnn survey     — Validate and inspect model × backend coverage and filter energy
  gnn benchmark  — Empirical cross-framework complexity benchmark
  gnn pull       — Copy a maintained template into an input directory
  gnn watch      — Monitor a directory and live-reparse on change
  gnn gui        — Run GUI processing (Step 22 artifacts or interactive servers)
  gnn mcp        — Inspect the MCP tool surface
  gnn lsp        — Launch Language Server

Exit-code contract: 0 = success, 1 = error, 2 = completed with warnings.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Final, List, Optional, cast

from gnn import __version__
from gnn.cli.handlers_complexity import (
    _cmd_benchmark,
    _cmd_complexity,
)
from gnn.cli.handlers_library import (
    _cmd_models,
    _cmd_pull,
    _cmd_templates,
)
from gnn.cli.handlers_ops import (
    _cmd_capabilities,
    _cmd_health,
    _cmd_preflight,
    _cmd_replay,
    _cmd_report,
    _cmd_reproduce,
    _cmd_witness,
)
from gnn.cli.handlers_pipeline import (
    _cmd_extract,
    _cmd_graph,
    _cmd_parse,
    _cmd_render,
    _cmd_run,
    _cmd_validate,
)
from gnn.cli.handlers_service import (
    _cmd_gui,
    _cmd_lsp,
    _cmd_mcp,
    _cmd_serve,
    _cmd_watch,
)
from gnn.cli.handlers_survey import _cmd_survey
from gnn.cli.helpers import (
    EXIT_ERROR,
    EXIT_SUCCESS,
    EXIT_WARNING,
    CommandHandler,
    _emit_json,
    _ensure_src_on_path,
    _envelope,
    _guard_input_file,
    _print_envelope,
    _print_extract_error,
    _render_yaml,
    _setup_logging,
    _utf8_output_streams,
)
from gnn.cli.parser import ArgumentUsageError, build_parser
from gnn.command_registry import COMMAND_HANDLERS as COMMAND_HANDLERS
from gnn.command_registry import installed_commands

FEATURES: dict[str, Any] = {
    "subcommands": True,
    "pipeline_execution": True,
    "file_validation": True,
    "file_parsing": True,
    "render_dispatch": True,
    "lsp_launch": True,
}


logger = logging.getLogger(__name__)


#: Sorted subcommand names exposed by this CLI (drives ``--help`` parity
#: checks and the ``cli.mcp`` tool listing).
SUBCOMMANDS: Final[tuple[str, ...]] = tuple(sorted(COMMAND_HANDLERS))


def _installed_command(arguments: list[str]) -> int | None:
    """Route only the leading command. Its provider owns every subsequent token."""
    cursor = 0
    while cursor < len(arguments) and arguments[cursor] in ("--verbose", "-v"):
        cursor += 1
    if cursor == len(arguments):
        return None
    name = arguments[cursor]
    if name in COMMAND_HANDLERS or name.startswith("-"):
        return None
    commands = installed_commands()
    if name not in commands:
        return None
    args = arguments[cursor + 1 :]
    try:
        point = commands[name]
        if point is None:
            raise ValueError("ambiguous or malformed gnn.cli declaration")
        _setup_logging(verbose=cursor > 0)
        handler = point.load()
        if not callable(handler):
            raise TypeError("entry point must be callable")
        try:
            result = handler(args)
        except SystemExit as exc:
            # argparse uses this path for help and usage errors.
            result = EXIT_SUCCESS if exc.code is None else exc.code
        if type(result) is not int or not 0 <= result <= 255:
            raise ValueError("command must return an integer exit code in 0..255")
        return result
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        message = f"Installed command {name!r} failed: {exc}"
        if "--json" in (args[: args.index("--")] if "--" in args else args):
            _print_envelope(
                "error",
                error={"code": "plugin_error", "message": message},
                command=name,
            )
        else:
            print(message, file=sys.stderr)
        return EXIT_ERROR


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint."""
    with _utf8_output_streams():
        arguments = sys.argv[1:] if argv is None else argv
        result = _installed_command(arguments)
        if result is not None:
            return result
        options = arguments[: arguments.index("--")] if "--" in arguments else arguments
        parser = build_parser(machine_errors="--json" in options)
        if not arguments or arguments[0] in ("-h", "--help"):
            names = [k for k, v in installed_commands().items() if v is not None]
            if names:
                parser.epilog = "Installed commands: " + ", ".join(names)
        try:
            args = parser.parse_args(arguments)
        except ArgumentUsageError as exc:
            candidate = next((arg for arg in options if not arg.startswith("-")), None)
            _print_envelope(
                "error",
                error={"code": "invalid_arguments", "message": str(exc)},
                command=candidate if candidate in COMMAND_HANDLERS else None,
            )
            return EXIT_ERROR

        # Setup logging
        _setup_logging(verbose=bool(getattr(args, "verbose", False)))

        # Ensure src/ is on sys.path for all subcommands
        _ensure_src_on_path()

        if not args.command:
            parser.print_help()
            return EXIT_WARNING

        # Dispatch — resolve the handler attribute at call time so the table
        # stays introspectable while module-level monkeypatching still applies.
        handler_name = COMMAND_HANDLERS.get(args.command)
        handler = globals().get(handler_name) if handler_name else None
        if handler is None:
            parser.print_help()
            return EXIT_ERROR

        try:
            return cast("int", handler(args))
        except KeyboardInterrupt:
            logger.error("%s command interrupted", args.command)
            if getattr(args, "json", False):
                _print_envelope(
                    "error",
                    error={
                        "code": f"{args.command}_interrupted",
                        "message": "Command interrupted",
                    },
                    command=args.command,
                )
            return EXIT_ERROR
        except Exception as exc:
            logger.error(
                "%s command failed: %s",
                args.command,
                exc,
                exc_info=bool(getattr(args, "verbose", False)),
            )
            if getattr(args, "json", False):
                _print_envelope(
                    "error",
                    error={"code": f"{args.command}_error", "message": str(exc)},
                    command=args.command,
                )
            return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())


def get_module_info() -> dict:
    """Return module metadata for composability and MCP discovery."""
    return {
        "name": "cli",
        "version": __version__,
        "description": "Unified command-line interface with subcommands",
        "features": FEATURES,
    }


__all__ = [
    "COMMAND_HANDLERS",
    "SUBCOMMANDS",
    "CommandHandler",
    "FEATURES",
    "__version__",
    "build_parser",
    "get_module_info",
    "main",
]
