"""Every ``gnn <command>`` shown in a documentation code block must exist.

``SUPPORT.md`` told users to run ``gnn doctor``, a subcommand the CLI never
had (argparse rejects it with "invalid choice"). The doc audits check links
and paths, not command names, so nothing caught it. This scans fenced code
blocks in the maintained Markdown (top-level guides, ``docs/`` and the
``src/`` module docs) for ``gnn`` invocations and checks the command, and the
nested command for ``templates``/``models``/``mcp``, against the live parser.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from gnn.cli.parser import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]

# A shell line in a fenced block: optional prompt, optional ``uv run`` with
# flags, then ``gnn`` and its command words.
COMMAND = re.compile(
    r"^\s*(?:\$\s+)?(?:uv run(?:\s+--[a-z-]+(?:=\S+)?)*\s+)?gnn\s+([a-z][a-z0-9-]*)(?:\s+([a-z][a-z0-9-]*))?"
)

# The changelog records commands as they were at each release.
HISTORICAL = {"CHANGELOG.md"}


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:  # noqa: SLF001 - argparse's own registry
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            return dict(action.choices)
    return {}


def _documented_commands() -> list[tuple[str, int, str, str | None]]:
    files = [p for p in REPO_ROOT.glob("*.md") if p.name not in HISTORICAL]
    files += sorted((REPO_ROOT / "docs").rglob("*.md"))
    files += sorted((REPO_ROOT / "src").rglob("*.md"))
    found: list[tuple[str, int, str, str | None]] = []
    for path in files:
        in_fence = False
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence and (match := COMMAND.match(line)):
                found.append(
                    (
                        str(path.relative_to(REPO_ROOT)),
                        number,
                        match.group(1),
                        match.group(2),
                    )
                )
    return found


def test_scan_finds_documented_commands() -> None:
    """Guard against a vacuous pass if the pattern stops matching."""
    commands = {command for _, _, command, _ in _documented_commands()}
    assert {"run", "validate", "health", "preflight"} <= commands


def test_documented_gnn_commands_exist() -> None:
    top = _subcommands(build_parser())
    problems = []
    for where, number, command, nested in _documented_commands():
        if command not in top:
            problems.append(f"{where}:{number}: gnn {command} is not a subcommand")
            continue
        children = _subcommands(top[command])
        if children and nested is not None and nested not in children:
            problems.append(
                f"{where}:{number}: gnn {command} {nested} is not a subcommand"
            )
    assert not problems, "\n".join(problems)
