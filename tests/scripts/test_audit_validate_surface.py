"""Tests for scripts/audit_validate_surface.py, the ``validate_gnn*`` surface audit.

local-gates.yml runs the audit, but the script reports its primary metric
(non-canonical ``validate_gnn*`` definitions) and still exits 0. A new
non-canonical definition would therefore pass the gate unnoticed. These tests
pin the live metrics with a ratchet that may only go down. They also cover the
AST classifier that recognises pure deprecation aliases, and the
manifest-consistency errors.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers import load_module_from_path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Ratchet: the measured number of non-canonical validate_gnn* definitions in
# src/gnn. Lower it when one is removed or added to the manifest; never raise
# it to admit a new non-canonical definition.
MAX_NONCANONICAL_DEFS = 3


def _load_audit() -> ModuleType:
    return load_module_from_path(
        "audit_validate_surface", REPO_ROOT / "scripts" / "audit_validate_surface.py"
    )


def _metrics(output: str) -> dict[str, int]:
    return {
        name: int(value)
        for name, value in re.findall(r"^METRIC (\w+)=(\d+)$", output, re.M)
    }


def test_live_surface_stays_within_the_ratchet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _load_audit().main() == 0
    captured = capsys.readouterr()
    metrics = _metrics(captured.out)
    assert metrics["validate_aliases_bad"] == 0
    assert metrics["validate_noncanonical_defs"] <= MAX_NONCANONICAL_DEFS, (
        "new non-canonical validate_gnn* definition(s):\n"
        + "\n".join(
            line for line in captured.err.splitlines() if "NON-CANONICAL" in line
        )
        + "\nRename to a canonical name or register it in "
        "scripts/validate_surface_manifest.json."
    )


def _function(source: str) -> ast.FunctionDef:
    node = ast.parse(source).body[0]
    assert isinstance(node, ast.FunctionDef)
    return node


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            'def old(x):\n    """Doc."""\n'
            "    warnings.warn('old', DeprecationWarning)\n    return new(x)\n",
            ("new", True),
        ),
        ("def old(x):\n    return mod.new(x)\n", ("new", False)),
        ("def old(x):\n    y = x\n    return new(y)\n", (None, False)),
        ("def old(x):\n    first(x)\n    return second(x)\n", (None, False)),
    ],
    ids=["warning-forward", "plain-forward", "extra-logic", "two-targets"],
)
def test_alias_body_classification(source: str, expected: tuple) -> None:
    assert _load_audit().classify_alias_body(_function(source)) == expected


def test_collect_defs_finds_every_definition_kind() -> None:
    source = (
        "from x import thing as validate_gnn_alias\n"
        "validate_gnn_assigned = other\n"
        "def validate_gnn_top():\n"
        "    def validate_gnn_inner():\n        pass\n"
        "class C:\n"
        "    def validate_gnn_method(self):\n        pass\n"
        "def unrelated():\n    pass\n"
    )
    defs = _load_audit().collect_defs(ast.parse(source), "m.py", set())
    assert {(d.name, d.kind) for d in defs} == {
        ("validate_gnn_alias", "import-alias"),
        ("validate_gnn_assigned", "assign"),
        ("validate_gnn_top", "function"),
        ("validate_gnn_inner", "nested"),
        ("validate_gnn_method", "method"),
    }


def test_old_name_mapped_to_non_canonical_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _load_audit()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "canonical": ["a.py:validate_gnn_a"],
                "old_names": {"b.py:old": "c.py:new"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(audit, "MANIFEST_PATH", manifest)
    with pytest.raises(SystemExit, match="maps to non-canonical"):
        audit.load_manifest()


def test_canonical_entry_without_definition_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _load_audit()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"canonical": ["missing.py:validate_gnn_missing"]}), encoding="utf-8"
    )
    monkeypatch.setattr(audit, "MANIFEST_PATH", manifest)
    with pytest.raises(SystemExit, match="has no definition in src/gnn"):
        audit.main()
