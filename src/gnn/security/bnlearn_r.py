"""Static admission for the direct bnlearn R runner.

This is a small, closed language of complete statements, not a general R
parser. No interpreter is started to make the decision. Accept only literal
network descriptions and inspection of networks declared in this file.
"""

from __future__ import annotations

import re

MAX_SCRIPT_BYTES = 256 * 1024
_MAX_LINE = 4096
_NAME = r"[A-Za-z][A-Za-z0-9_]*"
_NODE = rf"\[{_NAME}(?:\|{_NAME}(?::{_NAME})*)?\]"
_LIBRARY = re.compile(r"""library\(\s*(?:bnlearn|'bnlearn'|"bnlearn")\s*\)""")
_NETWORK = re.compile(
    rf"""(?P<name>{_NAME})\s*<-\s*(?P<qualified>bnlearn::)?model2network\("""
    rf"""\s*(?P<quote>['"])(?:{_NODE})+(?P=quote)\s*\)"""
)
_PRINT = re.compile(r"print\((.*)\)")
_LITERAL = re.compile(
    r"""(?:'[^'\\]*'|"[^"\\]*"|[+-]?[0-9]+(?:\.[0-9]+)?|TRUE|FALSE)"""
)
_INSPECT = re.compile(
    rf"(?P<qualified>bnlearn::)?(?:arcs|nodes|modelstring)\(\s*(?P<name>{_NAME})\s*\)"
)
_RESERVED = frozenset(
    "if else repeat while function for in next break TRUE FALSE NULL Inf NaN NA "
    "NA_integer_ NA_real_ NA_complex_ NA_character_ library bnlearn print "
    "model2network nodes arcs modelstring".split()
)


def first_unsupported_line(source: str) -> int | None:
    """Return a 1-based refusal line, or None after checking every statement."""
    attached = False
    networks: set[str] = set()
    statements = 0
    for number, raw in enumerate(source.split("\n"), start=1):
        if len(raw) > _MAX_LINE or any(
            ch != "\t" and not " " <= ch <= "~" for ch in raw
        ):
            return number
        line = raw.strip(" \t")
        if not line or line.startswith("#"):
            continue
        statements += 1
        if _LIBRARY.fullmatch(line):
            attached = True
            continue
        definition = _NETWORK.fullmatch(line)
        if definition:
            if (
                not (attached or definition["qualified"])
                or definition["name"] in _RESERVED
            ):
                return number
            networks.add(definition["name"])
            continue
        display = _PRINT.fullmatch(line)
        if display:
            value = display[1].strip()
            if _LITERAL.fullmatch(value) or value in networks:
                continue
            inspection = _INSPECT.fullmatch(value)
            if (
                inspection
                and (attached or inspection["qualified"])
                and inspection["name"] in networks
            ):
                continue
        return number
    return None if statements else 1
