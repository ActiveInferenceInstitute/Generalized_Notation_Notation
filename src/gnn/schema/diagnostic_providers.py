"""Diagnostic providers for named sections.

An extension that owns a section (for example ``## MyPlugin``) registers a
callable for that section name. ``gnn validate`` and both language servers run
:func:`run_diagnostic_providers` over each document, so the extension's
findings appear next to the built-in diagnostics without changing the parsers.

A provider receives a :class:`SectionContext` for every ``## <name>`` heading
it was registered for and returns ``GNNParseError`` diagnostics. A diagnostic
without a line is placed on the section heading, and one without a file gets
the document's file. Providers run in document order, then registration order;
an exception raised by a provider propagates to the caller.

Section names are plain strings matched against the stripped heading text, so
the registry needs no section-registry import.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import List, Optional

from gnn.schemas.section_contract import section_headings

from .types import GNNParseError

__all__ = [
    "DiagnosticProvider",
    "SectionContext",
    "register_diagnostic_provider",
    "registered_diagnostic_sections",
    "run_diagnostic_providers",
    "unregister_diagnostic_provider",
]


@dataclass(frozen=True)
class SectionContext:
    """One occurrence of a section handed to its diagnostic providers.

    Attributes:
        name: The section name the provider was registered for.
        body: The section text between its heading and the next ``## ``
            heading (or the end of the document).
        heading_line: 1-based line of the ``## `` heading.
        content: The whole document.
        file_path: The document's path when known.
    """

    name: str
    body: str
    heading_line: int
    content: str
    file_path: Optional[str] = None

    def line_of(self, body_line: int) -> int:
        """Return the document line of a 1-based line number within ``body``."""
        return self.heading_line + body_line


#: A provider maps one section occurrence to its diagnostics.
DiagnosticProvider = Callable[[SectionContext], Iterable[GNNParseError]]

_PROVIDERS: dict[str, list[DiagnosticProvider]] = {}
_LOCK = threading.Lock()


def register_diagnostic_provider(
    section: str, provider: DiagnosticProvider
) -> DiagnosticProvider:
    """Register ``provider`` for every ``## <section>`` heading.

    Returns ``provider`` unchanged. Registering the same provider twice for
    one section is a no-op.

    Raises:
        ValueError: ``section`` is empty or contains a line break.
        TypeError: ``provider`` is not callable.
    """
    name = section.strip()
    if not name or "\n" in name:
        raise ValueError(f"invalid section name {section!r}")
    if not callable(provider):
        raise TypeError("a diagnostic provider must be callable")
    with _LOCK:
        providers = _PROVIDERS.setdefault(name, [])
        if provider not in providers:
            providers.append(provider)
    return provider


def unregister_diagnostic_provider(section: str, provider: DiagnosticProvider) -> bool:
    """Remove ``provider`` from ``section``; return whether it was registered."""
    name = section.strip()
    with _LOCK:
        providers = _PROVIDERS.get(name, [])
        if provider not in providers:
            return False
        providers.remove(provider)
        if not providers:
            del _PROVIDERS[name]
        return True


def registered_diagnostic_sections() -> tuple[str, ...]:
    """Return the section names that have providers, sorted."""
    with _LOCK:
        return tuple(sorted(_PROVIDERS))


def run_diagnostic_providers(
    content: str, *, file_path: Optional[str] = None
) -> List[GNNParseError]:
    """Run the registered providers over every matching section of ``content``."""
    with _LOCK:
        snapshot = {name: list(providers) for name, providers in _PROVIDERS.items()}
    if not snapshot:
        return []
    lines = content.splitlines()
    headings = section_headings(content)
    diagnostics: List[GNNParseError] = []
    for index, (heading_line, heading) in enumerate(headings):
        providers = snapshot.get(heading)
        if not providers:
            continue
        end = headings[index + 1][0] - 1 if index + 1 < len(headings) else len(lines)
        context = SectionContext(
            name=heading,
            body="\n".join(lines[heading_line:end]),
            heading_line=heading_line,
            content=content,
            file_path=file_path,
        )
        for provider in providers:
            for diagnostic in provider(context):
                diagnostics.append(
                    replace(
                        diagnostic,
                        line=diagnostic.line or heading_line,
                        file=diagnostic.file or file_path,
                    )
                )
    return diagnostics
