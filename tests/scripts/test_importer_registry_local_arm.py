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
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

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


@pytest.mark.parametrize(
    ("repo", "archived"), [("active_fractal_rabbit", False), ("GEN24", True)]
)
def test_only_an_active_row_needs_a_local_arm(repo: str, archived: bool) -> None:
    registry = copy.deepcopy(_live())
    row = _row(registry, repo)
    assert row.get("archived", False) is archived
    del row["conformance"]["local_arm"]

    findings = registry_gate.Findings()
    registry_gate.check_schema(registry, findings)

    refused = [
        item
        for item in findings.items
        if item["code"] == "conformance-local-arm" and repo in item["message"]
    ]
    assert bool(refused) is not archived
    assert len(findings.items) == len(refused)


def _tagged_repository(tmp_path: Path) -> Dict[str, str]:
    """Create a repository whose tag names a commit with a known tree."""

    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.org"]
        return subprocess.run(
            ["git", *identity, *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "f").write_text("same file\n")
    git("add", "f")
    git("commit", "-q", "-m", "release")
    git("tag", "v1.0.0")
    return {
        "former_commit": "1" * 40,
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
    }


def _pinned(commit: str, *, archived: bool = False) -> Dict[str, Any]:
    pin = {"kind": "file", "path": "p.json", "tag": "v1.0.0", "commit": commit}
    conformance = {"name": "n", "local_arm": "arm"}
    row = {"repo": "r", "kind": "pin-only", "pin": pin, "conformance": conformance}
    return {**row, "archived": archived}


@pytest.mark.parametrize(
    ("commit", "archived", "record", "expected"),
    [
        ("current", False, {}, []),
        ("1" * 40, False, {}, [("warning", "pin-commit-former")]),
        ("1" * 40, True, {}, []),
        ("2" * 40, False, {}, [("error", "pin-commit")]),
        ("2" * 40, True, {}, [("error", "pin-commit")]),
        ("current", False, {"tree": "3" * 40}, [("error", "rewritten-tag-drift")]),
        ("current", False, {"commit": "3" * 40}, [("error", "rewritten-tag-drift")]),
        (
            "current",
            False,
            {"former_commit": "1" * 8},
            [("error", "rewritten-tag-shape")],
        ),
    ],
)
def test_a_pin_may_name_only_a_recorded_commit_of_its_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    commit: str,
    archived: bool,
    record: Dict[str, str],
    expected: List[Tuple[str, str]],
) -> None:
    tagged = _tagged_repository(tmp_path)
    monkeypatch.setattr(registry_gate, "ROOT", tmp_path)
    pinned = tagged["commit"] if commit == "current" else commit
    registry = {
        "rewritten_tags": {"v1.0.0": {**tagged, **record}},
        "importers": [_pinned(pinned, archived=archived)],
    }
    findings = registry_gate.Findings()
    registry_gate.check_rewritten_tags(registry, findings)
    registry_gate.check_pin_parity(registry, findings)
    assert [(i["level"], i["code"]) for i in findings.items] == expected
