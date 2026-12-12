"""GNN capability manifest: formats, frameworks, model kinds and contracts.

One deterministic ``gnn-capabilities/v1`` document (:func:`capabilities`)
answers what a GNN installation reads and writes without importing the
renderers, the parsers or NumPy:

* the formats GNN parses and serializes, with their file extensions;
* the model kinds GNN classifies (``gnn.extract.model_kinds``);
* every render framework with its declared render capabilities
  (``gnn.render.framework_registry``), its option schema
  (``gnn.render.admission``) and the model kinds it admits
  (``gnn.render.kind_refusals``);
* registered extension sections and the private naming rule
  (``gnn.schemas.extension_registry``);
* the reader profile (:data:`READER_PROFILE`): the modules that read models
  and the distributions they need;
* the schema and contract versions of GNN's published documents.

:func:`admissible_frameworks` answers backend admission for a model-kind set
from the same declarations the Step 11 compatibility gate reads, in the
gate's order: continuous compositions, mixed families, nonstationary
dynamics, the continuous or discrete state space, structural wrappers, and
the kinds a renderer refuses outright. Admission is decided at the kind
level: a framework that does not admit a kind set refuses every model with
those kinds, and an admitted framework can still refuse a particular model
for missing matrices, an authored planning horizon, an execution contract or
an agent coupling it does not render.

Usage::

    python -m gnn.capabilities [--kinds KIND[,KIND...]] [--compact]

prints the document (with an ``admission`` entry for ``--kinds``). ``gnn
capabilities --json`` wraps the same document in the CLI envelope.

The module imports only the standard library and GNN's stdlib-only leaves;
``tests/architecture`` pins that importing it loads no renderer and no NumPy.
"""

from __future__ import annotations

import argparse
import json
import sys
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from gnn.extract.model_kinds import MODEL_KIND_PRECEDENCE, ModelKind
from gnn.frameworks import ALL_FRAMEWORKS, LITE_FRAMEWORKS, RENDER_FRAMEWORKS
from gnn.render.admission import render_options_schema
from gnn.render.framework_registry import (
    FRAMEWORK_REGISTRY,
    get_default_frameworks,
    get_render_capabilities,
    supports_render_dimension,
)
from gnn.render.kind_refusals import refused_model_kinds

__all__ = [
    "CAPABILITIES_SCHEMA",
    "FORMAT_EXTENSIONS",
    "PARSE_FORMATS",
    "READER_PROFILE",
    "SERIALIZE_FORMATS",
    "admissible_frameworks",
    "capabilities",
    "framework_admission",
    "kind_admission",
    "main",
    "normalize_model_kinds",
]

CAPABILITIES_SCHEMA = "gnn-capabilities/v1"

#: Formats with a registered parser (``gnn.parsers.system.PARSER_REGISTRY``),
#: in registry order. Mirrored here so the manifest needs no parser import;
#: ``tests/gnn/test_capabilities.py`` pins the mirror to the registry.
PARSE_FORMATS: tuple[str, ...] = (
    "markdown",
    "scala",
    "lean",
    "coq",
    "python",
    "bnf",
    "ebnf",
    "isabelle",
    "maxima",
    "xml",
    "pnml",
    "json",
    "protobuf",
    "yaml",
    "xsd",
    "asn1",
    "pkl",
    "alloy",
    "z_notation",
    "tla_plus",
    "agda",
    "haskell",
    "pickle",
)

#: Formats with a registered serializer
#: (``gnn.parsers.system.SERIALIZER_REGISTRY``), in registry order.
SERIALIZE_FORMATS: tuple[str, ...] = (
    "markdown",
    "json",
    "xml",
    "yaml",
    "scala",
    "protobuf",
    "pkl",
    "xsd",
    "asn1",
    "lean",
    "coq",
    "python",
    "bnf",
    "ebnf",
    "isabelle",
    "maxima",
    "alloy",
    "z_notation",
    "tla_plus",
    "agda",
    "haskell",
    "pickle",
)

#: Input file extension -> format (``gnn.parsers.common.FORMAT_EXTENSION_MAP``).
FORMAT_EXTENSIONS: Mapping[str, str] = MappingProxyType(
    {
        ".md": "markdown",
        ".markdown": "markdown",
        ".gnn": "markdown",
        ".dsl": "markdown",
        ".scala": "scala",
        ".lean": "lean",
        ".v": "coq",
        ".py": "python",
        ".bnf": "bnf",
        ".ebnf": "ebnf",
        ".thy": "isabelle",
        ".mac": "maxima",
        ".max": "maxima",
        ".xml": "xml",
        ".pnml": "pnml",
        ".json": "json",
        ".proto": "protobuf",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".xsd": "xsd",
        ".asn1": "asn1",
        ".pkl": "pkl",
        ".pickle": "pickle",
        ".als": "alloy",
        ".z": "z_notation",
        ".zed": "z_notation",
        ".tla": "tla_plus",
        ".agda": "agda",
        ".hs": "haskell",
    }
)

#: The reader profile: the modules a consumer that only reads models uses,
#: and the distributions they need beyond the standard library. NumPy is
#: needed only to extract linear-Gaussian (continuous) models; without it
#: their extraction reports an error and every other reader result holds.
#: ``tests/architecture/test_reader_profile.py`` imports and runs these
#: modules in a fresh interpreter where every other third-party package is
#: blocked, and compares their model records with the full installation's.
READER_PROFILE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "modules": (
            "gnn.parsers",
            "gnn.extract",
            "gnn.extract.pomdp_extractor",
            "gnn.extract.model_kinds",
            "gnn.type_checker",
            "gnn.schemas.section_contract",
            "gnn.schemas.extension_registry",
            "gnn.importers",
            "gnn.model_record",
            "gnn.ontology.bridge",
            "gnn.capabilities",
            "gnn.pipeline.receipt_schemas",
        ),
        "requires": ("pyyaml", "defusedxml"),
        "continuous_extraction_requires": ("numpy",),
    }
)

KindsInput = Union[str, ModelKind, Iterable[Union[str, ModelKind]]]

_KIND_VALUES = tuple(kind.value for kind in ModelKind)
_CONTINUOUS = ModelKind.CONTINUOUS.value
_MULTI_AGENT = ModelKind.MULTI_AGENT.value
_FACTORED = ModelKind.FACTORED.value
_HYBRID = ModelKind.HYBRID.value
_NONSTATIONARY = ModelKind.NONSTATIONARY.value
_STRUCTURAL = ModelKind.STRUCTURAL.value


def normalize_model_kinds(kinds: KindsInput) -> frozenset[str]:
    """Return a non-empty set of ``ModelKind`` values.

    Accepts ``ModelKind`` members, their values (``"multi_agent"``), member
    names (``"MULTI_AGENT"``) or a comma-separated string. Raises
    ``ValueError`` for an empty set or an unknown kind.
    """
    if isinstance(kinds, (str, ModelKind)):
        items: List[Union[str, ModelKind]] = [kinds]
    else:
        items = list(kinds)
    values: set[str] = set()
    for item in items:
        if isinstance(item, ModelKind):
            values.add(item.value)
            continue
        for token in str(item).split(","):
            token = token.strip()
            if not token:
                continue
            value = token.lower()
            if value not in _KIND_VALUES:
                raise ValueError(
                    f"unknown model kind {token!r}; expected one of {list(_KIND_VALUES)}"
                )
            values.add(value)
    if not values:
        raise ValueError("model-kind set must not be empty")
    return frozenset(values)


def _framework_name(framework: str) -> str:
    return str(FRAMEWORK_REGISTRY[framework].get("name", framework))


def kind_admission(framework: str, kinds: KindsInput) -> Optional[str]:
    """Return why ``framework`` refuses every model of kind set ``kinds``.

    ``None`` means the kind set does not rule the framework out. Reasons use
    the Step 11 gate's refusal prefixes (``unsupported-composition:``,
    ``unsupported-factored-continuous:``, ``unsupported-nonstationary:``,
    ``unsupported-continuous-state:``, ``structural-spec:``,
    ``unsupported-discrete-state:``); a kind the framework's renderer refuses
    outright (``gnn.render.kind_refusals``) is reported under the renderer's
    own declared refusal class, as the renderer reports it. Raises
    ``ValueError`` for an unregistered framework or an invalid kind set.
    """
    if framework not in FRAMEWORK_REGISTRY:
        raise ValueError(f"unknown render framework {framework!r}")
    values = normalize_model_kinds(kinds)
    name = _framework_name(framework)

    def declares(dimension: str, value: str) -> bool:
        return supports_render_dimension(framework, dimension, value)

    continuous = _CONTINUOUS in values
    if values == {_MULTI_AGENT, _CONTINUOUS}:
        if declares("continuous_composition", "independent_agents") or declares(
            "continuous_composition", "joint_gaussian"
        ):
            return None
        return (
            f"unsupported-composition: {framework} renders neither independent "
            "nor joint Gaussian continuous agents"
        )
    factored_continuous = values == {_FACTORED, _CONTINUOUS}
    if (
        (continuous and len(values) > 1 and not factored_continuous)
        or (_HYBRID in values and not continuous)
    ) and not declares("mixed_family_composition", "whole"):
        families = [
            kind.value
            for kind in MODEL_KIND_PRECEDENCE
            if kind.value in values and kind.value != _CONTINUOUS
        ]
        return (
            "unsupported-composition: "
            + " × ".join([_CONTINUOUS, *families] if continuous else families)
            + f" — {framework} does not render mixed model families whole"
        )
    if factored_continuous:
        if declares("continuous_composition", "factored"):
            return None
        return (
            f"unsupported-factored-continuous: {name} renders the flat "
            "linear-Gaussian family only"
        )
    if _NONSTATIONARY in values and not declares("dynamics", "nonstationary"):
        return (
            f"unsupported-nonstationary: {framework} renders a single static "
            "transition tensor"
        )
    if continuous:
        if declares("state_space", "continuous") and declares(
            "continuous_composition", "flat"
        ):
            return None
        return f"unsupported-continuous-state: {name} supports discrete POMDPs only"
    if _STRUCTURAL in values:
        return "structural-spec: no renderable form — declares boundary structure only"
    if not declares("state_space", "discrete"):
        return (
            f"unsupported-discrete-state: {name} supports continuous "
            "linear-Gaussian models only"
        )
    refused = sorted(values & refused_model_kinds(framework))
    if refused:
        return f"unsupported-{framework}: refuses model kinds {refused}"
    return None


def framework_admission(kinds: KindsInput) -> Dict[str, Optional[str]]:
    """Return every render framework's refusal reason (``None`` = admitted)."""
    values = normalize_model_kinds(kinds)
    return {name: kind_admission(name, values) for name in FRAMEWORK_REGISTRY}


def admissible_frameworks(
    kinds: KindsInput, *, include_experimental: bool = True
) -> tuple[str, ...]:
    """Return the render frameworks that admit kind set ``kinds``.

    Frameworks keep registry (render) order. Experimental frameworks
    (``cpomdp``, ``thrml``), which a run renders only when selected
    explicitly, are omitted with ``include_experimental=False``. See the
    module docstring for what admission does and does not establish.
    """
    return tuple(
        name
        for name, reason in framework_admission(kinds).items()
        if reason is None
        and (
            include_experimental
            or not FRAMEWORK_REGISTRY[name].get("experimental", False)
        )
    )


#: The continuous compositions the gate distinguishes. A kind set without
#: ``continuous`` is admitted exactly when each of its kinds is admitted.
_CONTINUOUS_COMPOSITIONS: tuple[frozenset[str], ...] = (
    frozenset({_FACTORED, _CONTINUOUS}),
    frozenset({_MULTI_AGENT, _CONTINUOUS}),
)


def _framework_entry(name: str) -> Dict[str, Any]:
    spec = FRAMEWORK_REGISTRY[name]
    declared = get_render_capabilities(name)
    return {
        "name": spec.get("name", name),
        "description": spec.get("description"),
        "language": spec.get("language"),
        "file_extension": spec.get("file_extension"),
        "output_format": spec.get("output_format"),
        "experimental": bool(spec.get("experimental", False)),
        "supports_execution": bool(spec.get("supports_execution", False)),
        "render_capabilities": {
            dimension: list(values) for dimension, values in declared.items()
        },
        "refused_model_kinds": sorted(refused_model_kinds(name)),
        "admitted_model_kinds": [
            value for value in _KIND_VALUES if kind_admission(name, value) is None
        ],
        "admitted_continuous_compositions": [
            sorted(composition)
            for composition in _CONTINUOUS_COMPOSITIONS
            if kind_admission(name, composition) is None
        ],
        "execution_contracts": list(spec.get("execution_contracts", [])),
        "options": render_options_schema(name),
    }


def _contracts() -> Dict[str, Any]:
    from gnn.extract.pomdp_state import EXTRACTION_SCHEMA_VERSION
    from gnn.importers import IMPORTER_VARIABLES_SCHEMA, PIN_SCHEMA
    from gnn.model_record import RECORD_SCHEMA, model_record_schema
    from gnn.pipeline.receipt_schemas import (
        MANIFEST_INDEX_SCHEMA_VERSION,
        READABLE_MANIFEST_INDEX_VERSIONS,
        RUN_REPLAY_SCHEMA,
        receipt_schema_ids,
    )
    from gnn.schemas.extension_registry import REGISTRY_SCHEMA

    return {
        "capabilities": CAPABILITIES_SCHEMA,
        "model_record": RECORD_SCHEMA,
        "model_record_schema_id": model_record_schema()["$id"],
        "extraction": EXTRACTION_SCHEMA_VERSION,
        "importer_pin": PIN_SCHEMA,
        "importer_variables": IMPORTER_VARIABLES_SCHEMA,
        "extension_sections": REGISTRY_SCHEMA,
        "run_replay": RUN_REPLAY_SCHEMA,
        "run_manifest_index": MANIFEST_INDEX_SCHEMA_VERSION,
        "run_manifest_index_readable": list(READABLE_MANIFEST_INDEX_VERSIONS),
        "receipt_schemas": receipt_schema_ids(),
    }


def capabilities() -> Dict[str, Any]:
    """Return the ``gnn-capabilities/v1`` document (deterministic per install)."""
    from gnn.command_registry import installed_commands
    from gnn.model_record import gnn_identity
    from gnn.schemas.extension_registry import registry_document

    commands = installed_commands()
    document: Dict[str, Any] = {
        "schema": CAPABILITIES_SCHEMA,
        "gnn": gnn_identity(),
        "formats": {
            "parse": list(PARSE_FORMATS),
            "serialize": list(SERIALIZE_FORMATS),
            "parse_only": [
                fmt for fmt in PARSE_FORMATS if fmt not in SERIALIZE_FORMATS
            ],
            "extensions": dict(FORMAT_EXTENSIONS),
        },
        "model_kinds": {
            "values": list(_KIND_VALUES),
            "precedence": [kind.value for kind in MODEL_KIND_PRECEDENCE],
        },
        "frameworks": {name: _framework_entry(name) for name in FRAMEWORK_REGISTRY},
        "framework_sets": {
            "render": list(RENDER_FRAMEWORKS),
            "default": get_default_frameworks(),
            "lite": list(LITE_FRAMEWORKS),
            "execution_only": [
                name for name in ALL_FRAMEWORKS if name not in FRAMEWORK_REGISTRY
            ],
        },
        "extension_sections": registry_document(),
        "profiles": {
            "reader": {key: list(value) for key, value in READER_PROFILE.items()}
        },
        "contracts": _contracts(),
    }
    if commands:
        document["plugins"] = {
            "gnn.cli": [k for k, v in commands.items() if v is not None],
            "unavailable_commands": [k for k, v in commands.items() if v is None],
        }
    return document


def admission_document(kinds: KindsInput) -> Dict[str, Any]:
    """Return the admission answer for one kind set (``--kinds``)."""
    values = normalize_model_kinds(kinds)
    reasons = framework_admission(values)
    return {
        "model_kinds": sorted(values),
        "admissible": [name for name, reason in reasons.items() if reason is None],
        "refusals": {name: reason for name, reason in reasons.items() if reason},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: print the capability document; exit 1 for an invalid ``--kinds``."""
    parser = argparse.ArgumentParser(
        prog="python -m gnn.capabilities",
        description=f"Print the {CAPABILITIES_SCHEMA} document.",
    )
    parser.add_argument(
        "--kinds",
        help="comma-separated model kinds; adds the frameworks that admit them",
    )
    parser.add_argument(
        "--compact", action="store_true", help="print compact JSON on one line"
    )
    args = parser.parse_args(argv)
    payload: Dict[str, Any] = capabilities()
    code = 0
    if args.kinds is not None:
        try:
            payload["admission"] = admission_document(args.kinds)
        except ValueError as exc:
            payload = {
                "status": "error",
                "error": {"code": "invalid_model_kinds", "message": str(exc)},
            }
            code = 1
    indent = None if args.compact else 2
    separators = (",", ":") if args.compact else None
    sys.stdout.write(
        json.dumps(
            payload,
            indent=indent,
            separators=separators,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )
    return code


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    sys.exit(main())
