"""Installed command declarations shared by CLI dispatch and capabilities.

Reading entry point metadata never imports a provider. Built-ins are reserved
and two providers cannot silently resolve the same name by installation order.
"""

from __future__ import annotations

import re
from collections import defaultdict
from importlib.metadata import EntryPoint, entry_points
from typing import Final

#: Command name → handler attribute name in gnn.cli. Kept as a
#: module-level data table so tooling and tests can introspect the CLI
#: surface without importing handler objects, and so dispatch resolves
#: the attribute at call time (module-level monkeypatching still works).
COMMAND_HANDLERS: Final[dict[str, str]] = {
    "run": "_cmd_run",
    "validate": "_cmd_validate",
    "parse": "_cmd_parse",
    "extract": "_cmd_extract",
    "render": "_cmd_render",
    "report": "_cmd_report",
    "replay": "_cmd_replay",
    "capabilities": "_cmd_capabilities",
    "reproduce": "_cmd_reproduce",
    "preflight": "_cmd_preflight",
    "health": "_cmd_health",
    "serve": "_cmd_serve",
    "templates": "_cmd_templates",
    "models": "_cmd_models",
    "pull": "_cmd_pull",
    "lsp": "_cmd_lsp",
    "watch": "_cmd_watch",
    "graph": "_cmd_graph",
    "gui": "_cmd_gui",
    "mcp": "_cmd_mcp",
    "survey": "_cmd_survey",
    "benchmark": "_cmd_benchmark",
    "complexity": "_cmd_complexity",
    "witness": "_cmd_witness",
}


_COMMAND = re.compile(r"[a-z][a-z0-9_-]*")
_HANDLER = re.compile(r"[a-zA-Z_]\w*(?:\.\w+)*:[a-zA-Z_]\w*(?:\.\w+)*", re.ASCII)


def installed_commands() -> dict[str, EntryPoint | None]:
    """Return valid installed names in order. None denotes an unusable declaration."""
    providers: dict[str, list[EntryPoint]] = defaultdict(list)
    for ep in entry_points(group="gnn.cli"):
        if _COMMAND.fullmatch(ep.name) and ep.name not in COMMAND_HANDLERS:
            providers[ep.name].append(ep)
    return {
        name: entries[0]
        if len(entries) == 1 and _HANDLER.fullmatch(entries[0].value)
        else None
        for name, entries in sorted(providers.items())
    }
