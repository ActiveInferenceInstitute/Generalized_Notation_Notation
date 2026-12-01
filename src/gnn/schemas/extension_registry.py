"""Registry and naming rule for GNN extension sections (stdlib-only).

A GNN Markdown file may carry sections outside the section contract
(:mod:`gnn.schemas.section_contract`): a binding to another tool, a lab
protocol, review notes. Every parser keeps such a section verbatim, and every
registered format carries it through a round trip, but the language did not
say which names are meaningful or who defines them. This module does.

Every ``## <name>`` heading falls in exactly one class
(:func:`classify_section`):

``contract``
    A section of the section contract, compared with whitespace collapsed
    as the Markdown parser compares headings.
``registered``
    A name listed in :data:`REGISTERED_EXTENSION_SECTIONS`, with an owner, a
    purpose and an optional schema reference for its body.
``private``
    An unregistered section that follows the private naming rule
    ``X-<Owner>-<Name>`` (:data:`PRIVATE_SECTION_PATTERN`), for example
    ``## X-Acme-LabBinding``. GNN never registers or defines a name that
    starts with ``X-``, so a private section cannot collide with a contract or
    registered name, and the owner segment keeps two owners' sections apart.
``unregistered``
    Any other heading. Parsers still keep it verbatim; tools may warn.

Registration is a reviewed change to this module: add an
:class:`ExtensionSection` entry to :data:`REGISTERED_EXTENSION_SECTIONS`.
:func:`registration_problems` states the rules an entry must meet, and the
test suite applies it to every entry. A registered name is a plain identifier
(no ``X-`` prefix), so a private section that becomes registered is renamed
once, from ``X-<Owner>-<Name>`` to the registered name. GNN registers no
section of its own here today.

The grammar production is ``extension_section`` in
``src/gnn/grammars/ebnf.ebnf``. This module imports only the standard library
and the section contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional

from gnn.schemas.section_contract import (
    CANONICAL_GNN_SECTIONS,
    OPTIONAL_SECTIONS,
    REQUIRED_SECTIONS,
)

__all__ = [
    "REGISTRY_SCHEMA",
    "PRIVATE_SECTION_PREFIX",
    "PRIVATE_SECTION_PATTERN",
    "REGISTERED_NAME_PATTERN",
    "CONTRACT_SECTIONS",
    "ExtensionSection",
    "REGISTERED_EXTENSION_SECTIONS",
    "SectionClass",
    "classify_section",
    "classify_sections",
    "get_extension_section",
    "is_private_section_name",
    "registered_sections",
    "registration_problems",
    "registry_document",
]

REGISTRY_SCHEMA = "gnn-extension-sections/v1"

#: Prefix that marks an unregistered, owner-private extension section.
PRIVATE_SECTION_PREFIX = "X-"

#: ``X-<Owner>-<Name>``: an owner token (letters and digits) and a section
#: name (an identifier), each starting with a letter.
PRIVATE_SECTION_PATTERN = re.compile(
    r"^X-(?P<owner>[A-Za-z][A-Za-z0-9]*)-(?P<name>[A-Za-z][A-Za-z0-9_]*)$"
)

#: Registered names are plain identifiers, like the contract's own names.
REGISTERED_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

#: Every name the section contract defines, required, optional or canonical.
CONTRACT_SECTIONS: tuple[str, ...] = tuple(
    dict.fromkeys((*CANONICAL_GNN_SECTIONS, *REQUIRED_SECTIONS, *OPTIONAL_SECTIONS))
)

SectionClass = Literal["contract", "registered", "private", "unregistered"]


@dataclass(frozen=True)
class ExtensionSection:
    """One registered extension section.

    ``owner`` names the project or group that defines the section body;
    ``purpose`` says what the section carries; ``schema`` optionally points
    at a machine-readable description of the body (a URL, or a path inside
    the owner's published package). GNN does not interpret the body.
    """

    name: str
    owner: str
    purpose: str
    schema: Optional[str] = None

    def to_dict(self) -> Dict[str, Optional[str]]:
        """Return the JSON form used by :func:`registry_document`."""
        return {
            "name": self.name,
            "owner": self.owner,
            "purpose": self.purpose,
            "schema": self.schema,
        }


#: Registered extension sections, keyed by section name.
REGISTERED_EXTENSION_SECTIONS: Mapping[str, ExtensionSection] = MappingProxyType({})


def _collapse(heading: str) -> str:
    """Compare headings as the Markdown parser does: whitespace collapsed."""
    return re.sub(r"\s+", "", heading)


_CONTRACT_COLLAPSED = frozenset(_collapse(name) for name in CONTRACT_SECTIONS)


def is_private_section_name(name: str) -> bool:
    """Return whether ``name`` follows the ``X-<Owner>-<Name>`` rule."""
    return PRIVATE_SECTION_PATTERN.fullmatch(name.strip()) is not None


def get_extension_section(name: str) -> Optional[ExtensionSection]:
    """Return the registration for ``name``, or ``None``."""
    return REGISTERED_EXTENSION_SECTIONS.get(name.strip())


def registered_sections() -> tuple[ExtensionSection, ...]:
    """Return every registered extension section, sorted by name."""
    return tuple(
        REGISTERED_EXTENSION_SECTIONS[name]
        for name in sorted(REGISTERED_EXTENSION_SECTIONS)
    )


def classify_section(name: str) -> SectionClass:
    """Classify one ``## <name>`` heading (see the module docstring)."""
    heading = name.strip()
    if _collapse(heading) in _CONTRACT_COLLAPSED:
        return "contract"
    if heading in REGISTERED_EXTENSION_SECTIONS:
        return "registered"
    if is_private_section_name(heading):
        return "private"
    return "unregistered"


def classify_sections(names: Iterable[str]) -> List[Dict[str, Any]]:
    """Describe every non-contract heading in ``names``, in input order.

    Pass a parsed model's ``raw_sections`` keys (or any heading sequence).
    Each record carries ``name``, ``class`` (``registered``, ``private`` or
    ``unregistered``), ``owner`` (from the registration or the private name,
    else ``None``) and ``schema`` (registered sections only).
    """
    records: List[Dict[str, Any]] = []
    for name in names:
        section_class = classify_section(name)
        if section_class == "contract":
            continue
        heading = name.strip()
        owner: Optional[str] = None
        schema: Optional[str] = None
        if section_class == "registered":
            entry = REGISTERED_EXTENSION_SECTIONS[heading]
            owner, schema = entry.owner, entry.schema
        elif section_class == "private":
            match = PRIVATE_SECTION_PATTERN.fullmatch(heading)
            owner = match.group("owner") if match else None
        records.append(
            {"name": heading, "class": section_class, "owner": owner, "schema": schema}
        )
    return records


def registration_problems(
    entry: ExtensionSection,
    registered: Optional[Mapping[str, ExtensionSection]] = None,
) -> List[str]:
    """Return why ``entry`` cannot be registered (empty when it can).

    The name must be a plain identifier that is neither a contract name (with
    whitespace collapsed, ignoring case) nor a private ``X-`` name, and must
    not already be registered to a different entry in ``registered`` (default:
    :data:`REGISTERED_EXTENSION_SECTIONS`). The owner and purpose must be
    non-empty text, and a schema reference, when given, must be non-empty.
    """
    table = REGISTERED_EXTENSION_SECTIONS if registered is None else registered
    problems: List[str] = []
    name = entry.name
    if not REGISTERED_NAME_PATTERN.fullmatch(name):
        problems.append(f"name {name!r} is not a plain identifier")
    if name.startswith(PRIVATE_SECTION_PREFIX):
        problems.append(
            f"name {name!r} uses the private {PRIVATE_SECTION_PREFIX} prefix"
        )
    if _collapse(name).casefold() in {
        contract.casefold() for contract in _CONTRACT_COLLAPSED
    }:
        problems.append(f"name {name!r} is a section-contract name")
    existing = table.get(name)
    if existing is not None and existing != entry:
        problems.append(f"name {name!r} is already registered to {existing.owner!r}")
    if not entry.owner.strip():
        problems.append("owner is empty")
    if not entry.purpose.strip():
        problems.append("purpose is empty")
    if entry.schema is not None and not entry.schema.strip():
        problems.append("schema reference is empty")
    return problems


def registry_document() -> Dict[str, Any]:
    """Return the registry as one JSON-ready document (deterministic)."""
    return {
        "schema": REGISTRY_SCHEMA,
        "contract_sections": list(CONTRACT_SECTIONS),
        "registered": [entry.to_dict() for entry in registered_sections()],
        "private_prefix": PRIVATE_SECTION_PREFIX,
        "private_pattern": PRIVATE_SECTION_PATTERN.pattern,
    }
