"""Single canonical GNN section contract (W2-01).

One home for the GNN section universe and the required/optional
classification. Consumers:

- ``schemas/json.json`` / ``schemas/yaml.yaml`` formal artifacts — pinned to
  this table by ``tests/gnn/test_section_contract.py``; edit the table, not
  the schema files.
- ``schema_validator.GNNValidator`` markdown-structure gate (compliance).
- ``validation.mcp.check_schema_compliance_mcp`` (compliance).
- ``gnn.schema.validate_required_sections`` (parse) and
  ``gnn.schema.validate_compliance_sections`` (compliance), used by
  ``gnn validate`` and both language servers.
- ``type_checker`` section-presence maps and report renderers (display).

Two gate levels exist by design, both defined here:

- *Compliance level* — ``COMPLIANCE_REQUIRED_SECTIONS`` (also exported as
  ``REQUIRED_SECTIONS``): the normative GNN v1 contract, i.e. the nine
  sections the formal schema artifacts require.
- *Parse level* — ``PARSE_REQUIRED_SECTIONS``: the five sections without which
  a document cannot be read as a model (``GNN-E001``). Structurally
  incomplete documents are still parsed and reported on, and the remaining
  compliance sections are reported separately (``GNN-W004``).

The parse level is a subset of the compliance level.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# Canonical GNN section headers, in declared order. Used to build
# section-presence maps and to drive section-aware parsing.
CANONICAL_GNN_SECTIONS: tuple[str, ...] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Equations",
    "Time",
    "ActInfOntologyAnnotation",
    "ModelParameters",
    "Footer",
    "Signature",
)

# Normative required sections (compliance level), in declared order —
# mirrors the ``required`` list in schemas/json.json and
# ``required_sections`` in schemas/yaml.yaml.
REQUIRED_SECTIONS: tuple[str, ...] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Time",
    "Footer",
)

#: Compliance level, named for its gate. The same tuple as ``REQUIRED_SECTIONS``.
COMPLIANCE_REQUIRED_SECTIONS: tuple[str, ...] = REQUIRED_SECTIONS

#: Parse level: without these a document cannot be read as a GNN model.
PARSE_REQUIRED_SECTIONS: tuple[str, ...] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "StateSpaceBlock",
    "Connections",
)

# Recognised-but-optional sections (compliance level) — mirrors
# ``optional_sections`` in schemas/yaml.yaml.
OPTIONAL_SECTIONS: tuple[str, ...] = (
    "ImageFromPaper",
    "Equations",
    "ActInfOntologyAnnotation",
    "ModelParameters",
    "Signature",
)

# Section header name -> snake_case property key used by schemas/json.json.
JSON_SECTION_KEYS: dict[str, str] = {
    "GNNSection": "gnn_section",
    "GNNVersionAndFlags": "gnn_version_and_flags",
    "ModelName": "model_name",
    "ModelAnnotation": "model_annotation",
    "StateSpaceBlock": "state_space_block",
    "Connections": "connections",
    "InitialParameterization": "initial_parameterization",
    "Time": "time",
    "Footer": "footer",
    "Equations": "equations",
    "ActInfOntologyAnnotation": "act_inf_ontology_annotation",
    "ModelParameters": "model_parameters",
    "Signature": "signature",
    "ImageFromPaper": "image_from_paper",
}


class SectionLevel(StrEnum):
    """The two required-section gates of the section contract."""

    PARSE = "parse"
    COMPLIANCE = "compliance"


def required_sections(level: SectionLevel | str) -> tuple[str, ...]:
    """Return the sections a gate level requires, in contract order."""
    if SectionLevel(level) is SectionLevel.PARSE:
        return PARSE_REQUIRED_SECTIONS
    return COMPLIANCE_REQUIRED_SECTIONS


def section_headings(content: str) -> list[tuple[int, str]]:
    """Return ``(line, heading)`` for every ``## `` heading, in document order.

    ``line`` is 1-based; the heading is the stripped text after ``## ``.
    """
    headings: list[tuple[int, str]] = []
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("## "):
            headings.append((line_no, stripped[3:].strip()))
    return headings


def missing_required_sections(content: str, level: SectionLevel | str) -> list[str]:
    """Return the sections ``level`` requires that ``content`` lacks.

    The order is the contract's, so the result never depends on set order.
    """
    present = {heading for _, heading in section_headings(content)}
    return [section for section in required_sections(level) if section not in present]


@dataclass(frozen=True)
class SectionCompliance:
    """Which compliance-level sections a document lacks."""

    missing: tuple[str, ...]

    @property
    def compliant(self) -> bool:
        """Whether every compliance-level section is present."""
        return not self.missing

    @property
    def parse_level_missing(self) -> tuple[str, ...]:
        """The missing sections that the parse level also requires."""
        return tuple(s for s in self.missing if s in PARSE_REQUIRED_SECTIONS)

    def to_dict(self) -> dict[str, object]:
        """JSON-ready form used by ``gnn validate`` and the HTTP API."""
        return {
            "level": SectionLevel.COMPLIANCE.value,
            "compliant": self.compliant,
            "missing_sections": list(self.missing),
        }


def check_section_compliance(content: str) -> SectionCompliance:
    """Report the compliance-level sections ``content`` lacks."""
    return SectionCompliance(
        tuple(missing_required_sections(content, SectionLevel.COMPLIANCE))
    )
