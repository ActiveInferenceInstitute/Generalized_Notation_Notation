"""Every active registry row must name its local conformance command.

Hosted conformance jobs do not run while GitHub Actions is disabled, so the
registry's evidence is each row's local `conformance.local_arm`. The schema gate
refuses an active row that omits it; archived rows keep their historical pins
and are exempt.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = REPO_ROOT / "scripts" / "check_importer_registry.py"
_spec = importlib.util.spec_from_file_location(
    "check_importer_registry_local_arm", _SCRIPT
)
assert _spec is not None and _spec.loader is not None
registry_gate = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("check_importer_registry_local_arm", registry_gate)
_spec.loader.exec_module(registry_gate)


def _live() -> Dict[str, Any]:
    return json.loads(
        (REPO_ROOT / "docs" / "downstream" / "importers.json").read_text()
    )


def _codes(registry: Dict[str, Any]) -> List[str]:
    findings = registry_gate.Findings()
    registry_gate.check_schema(registry, findings)
    return [item["code"] for item in findings.items]


def _row(registry: Dict[str, Any], repo: str) -> Dict[str, Any]:
    for row in registry["importers"]:
        if row["repo"] == repo:
            return row
    raise AssertionError(f"{repo} is not in the live registry")


def test_live_registry_passes() -> None:
    assert _codes(_live()) == []


def test_active_row_without_local_arm_fails() -> None:
    registry = copy.deepcopy(_live())
    row = _row(registry, "active_fractal_rabbit")
    assert row.get("archived", False) is False
    del row["conformance"]["local_arm"]

    findings = registry_gate.Findings()
    registry_gate.check_schema(registry, findings)

    assert [
        item
        for item in findings.items
        if item["code"] == "conformance-local-arm"
        and "active_fractal_rabbit" in item["message"]
    ]


def test_archived_row_may_omit_local_arm() -> None:
    registry = copy.deepcopy(_live())
    row = _row(registry, "GEN24")
    assert row["archived"] is True
    del row["conformance"]["local_arm"]

    assert _codes(registry) == []
