"""Shared line-level grammar for GNN Markdown sections.

One definition of the per-line rules that ``gnn.schema.parser`` (diagnostics)
and ``gnn.parsers.markdown_parser.MarkdownGNNParser`` (model building) both
apply, so the two cannot drift apart again (core-023/024/033/041).

Rules (``docs/gnn/gnn_syntax.md``):

* ``VARIABLE_NAME``: a Unicode identifier that may contain ``'`` and ``+``
  (``s'``, ``s_t+1``, ``γ``). ``PARAMETER_NAME`` is the same without ``+``.
* Variable declaration head: ``name[dims,type=...]``.
* Connection: ``endpoint OP endpoint [":" label]`` where an endpoint is a
  name or a parenthesised group ``(a, b)``; ``OP`` is ``>``, ``->`` or ``→``
  (directed) or ``-`` (undirected). A group expands to one edge per
  (source, target) pair.
* Parameter assignment head: ``name = value``.
* Comments: :func:`strip_line_comment` cuts one physical line at its first
  ``#`` (the rule for StateSpaceBlock, Connections and per-line
  parameterization scanning, where a multi-line matrix keeps its brackets
  open across lines). :func:`split_inline_comment` is for a complete value:
  it ignores ``#`` inside brackets or quotes.

All functions are pure and take one line (or one joined value).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

VARIABLE_NAME = r"(?:[^\W\d]|')[\w'+]*"
PARAMETER_NAME = r"(?:[^\W\d]|')[\w']*"
_ENDPOINT = (
    rf"(?:{VARIABLE_NAME}|\(\s*{VARIABLE_NAME}(?:\s*,\s*{VARIABLE_NAME})*\s*,?\s*\))"
)

DIRECTED_OPERATORS = (">", "->", "→")
UNDIRECTED_OPERATORS = ("-",)

_CONNECTION_RE = re.compile(
    rf"^(?P<source>{_ENDPOINT})\s*"
    r"(?P<op>->|→|>|-)\s*"
    rf"(?P<target>{_ENDPOINT})"
    r"(?:\s*:\s*(?P<label>[\w]+))?$"
)
_NAME_RE = re.compile(VARIABLE_NAME)
_VARIABLE_HEAD_RE = re.compile(rf"^(?P<name>{VARIABLE_NAME})\[(?P<body>[^\]]+)\]")
_ASSIGNMENT_HEAD_RE = re.compile(rf"^(?P<name>{PARAMETER_NAME})\s*=\s*(?P<value>.*)$")


@dataclass(frozen=True)
class ConnectionLine:
    """One parsed connection line (before group expansion)."""

    sources: tuple[str, ...]
    targets: tuple[str, ...]
    operator: str
    label: Optional[str] = None

    @property
    def directed(self) -> bool:
        return self.operator in DIRECTED_OPERATORS

    def edges(self) -> list[tuple[str, str]]:
        """Every (source, target) pair a grouped endpoint expands to."""
        return [(source, target) for source in self.sources for target in self.targets]


def strip_line_comment(line: str) -> str:
    """Return one physical line without its ``#`` comment, stripped."""
    if "#" in line:
        line = line[: line.index("#")]
    return line.strip()


def split_inline_comment(line: str) -> tuple[str, Optional[str]]:
    """Split a complete value at its first ``#`` outside brackets or quotes.

    ``#`` inside a ``{...}`` matrix row, a ``[...]`` list, a ``(...)`` tuple
    or a quoted string is data; a trailing ``# comment`` after balanced
    constructs is removed.

    Returns:
        ``(code_without_comment, comment_or_None)``.
    """
    depth = 0
    quote: Optional[str] = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == quote:
                quote = None
            elif ch == "\\":
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "#" and depth == 0:
            return line[:i].strip(), line[i + 1 :].strip()
        i += 1
    return line.strip(), None


def parse_connection_line(code: str) -> Optional[ConnectionLine]:
    """Parse one comment-free connection line, or ``None`` if ungrammatical."""
    match = _CONNECTION_RE.match(code.strip())
    if match is None:
        return None
    return ConnectionLine(
        sources=tuple(_NAME_RE.findall(match.group("source"))),
        targets=tuple(_NAME_RE.findall(match.group("target"))),
        operator=match.group("op"),
        label=match.group("label"),
    )


def parse_variable_head(code: str) -> Optional[tuple[str, str]]:
    """Return ``(name, bracket_body)`` of a declaration, or ``None``."""
    match = _VARIABLE_HEAD_RE.match(code.strip())
    if match is None:
        return None
    return match.group("name"), match.group("body")


def parse_assignment_head(code: str) -> Optional[tuple[str, str]]:
    """Return ``(name, value_text)`` of a ``name = value`` line, or ``None``."""
    match = _ASSIGNMENT_HEAD_RE.match(code)
    if match is None:
        return None
    return match.group("name"), match.group("value")


__all__ = [
    "DIRECTED_OPERATORS",
    "PARAMETER_NAME",
    "UNDIRECTED_OPERATORS",
    "VARIABLE_NAME",
    "ConnectionLine",
    "parse_assignment_head",
    "parse_connection_line",
    "parse_variable_head",
    "split_inline_comment",
    "strip_line_comment",
]
