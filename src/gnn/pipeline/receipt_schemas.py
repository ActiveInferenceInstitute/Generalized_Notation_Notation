#!/usr/bin/env python3
"""Published JSON Schemas for GNN run receipts (standard library only).

Consumers can discover the run and Step 11 receipt formats by name:

* the execution summary identity — the identity fields of
  ``00_pipeline_summary/pipeline_execution_summary.json``
  (``run_summary_identity``);
* the manifest index ``v3_run_manifest/index.json``, schema version
  :data:`MANIFEST_INDEX_SCHEMA_VERSION` (``run_manifest_index``);
* the replay receipt :data:`RUN_REPLAY_SCHEMA` returned by
  ``gnn.pipeline.run_manifest.replay_run_manifest`` and printed by
  ``gnn replay --json`` (``run_replay``);
* the Step 11 ``render_processing_summary.json`` (``render_processing_summary``).
  :func:`verify_render_pair` checks the source and every recorded output
  for a particular framework, run and effective configuration.

The schemas (JSON Schema draft 2020-12) ship as package data in
``gnn.schemas``; :func:`receipt_schema` loads one by name. This module and the
lazy ``gnn.pipeline`` package root import only the standard library, so a
consumer can read the schemas, and compute :func:`summary_sha256`, without
the pipeline's runtime dependencies. Validating a document against a schema
needs a JSON Schema validator such as ``jsonschema``, which this module does
not import. The producers read the constants below, so a version change
moves the schema and the writer together.
"""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from types import MappingProxyType
from typing import Any, Dict, Mapping

from ._render_receipt import (
    RENDER_PROCESSING_SUMMARY_SCHEMA,
    VerifiedRenderPair,
    render_config_sha256,
    verify_render_pair,
)

__all__ = [
    "MANIFEST_INDEX_SCHEMA_VERSION",
    "READABLE_MANIFEST_INDEX_VERSIONS",
    "RECEIPT_SCHEMA_FILES",
    "RENDER_PROCESSING_SUMMARY_SCHEMA",
    "RUN_REPLAY_SCHEMA",
    "VerifiedRenderPair",
    "receipt_schema",
    "receipt_schema_ids",
    "render_config_sha256",
    "summary_sha256",
    "verify_render_pair",
]

#: Identifier carried in the ``schema`` key of every replay receipt.
RUN_REPLAY_SCHEMA = "gnn.run_replay/v1"

#: ``schema_version`` written to ``v3_run_manifest/index.json``.
MANIFEST_INDEX_SCHEMA_VERSION = "3.2"

#: Index versions the verifier reads (3.1 predates the binary inventory).
READABLE_MANIFEST_INDEX_VERSIONS: tuple[str, ...] = ("3.1", "3.2")

#: Schema name -> file in the ``gnn.schemas`` package.
RECEIPT_SCHEMA_FILES: Mapping[str, str] = MappingProxyType(
    {
        "run_summary_identity": "run_summary_identity.schema.json",
        "run_manifest_index": "run_manifest_index.schema.json",
        "run_replay": "run_replay.schema.json",
        "render_processing_summary": "render_processing_summary.schema.json",
    }
)


def receipt_schema(name: str) -> Dict[str, Any]:
    """Return the JSON Schema called ``name`` (a key of RECEIPT_SCHEMA_FILES).

    Raises ``KeyError`` for an unknown name.
    """
    filename = RECEIPT_SCHEMA_FILES[name]
    text = (files("gnn.schemas") / filename).read_text(encoding="utf-8")
    schema: Dict[str, Any] = json.loads(text)
    return schema


def receipt_schema_ids() -> Dict[str, str]:
    """Return each receipt schema's ``$id``, keyed by schema name."""
    return {name: str(receipt_schema(name)["$id"]) for name in RECEIPT_SCHEMA_FILES}


def summary_sha256(summary: Mapping[str, Any]) -> str:
    """Return the digest the manifest index binds an execution summary with.

    SHA-256 over ``json.dumps(summary, sort_keys=True, ensure_ascii=False)``
    encoded as UTF-8; the index records it as ``provenance.summary_sha256``.
    """
    canonical = json.dumps(summary, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
