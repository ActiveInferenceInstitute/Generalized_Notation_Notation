#!/usr/bin/env python3
"""Tests for ``scripts/downstream_canary.py``.

The canary runs ``gnn.importers check --typecheck --json`` over registry rows
with two GNN source trees and reports findings that appear or disappear.
These tests use a stub runner, so no subprocess or network is involved:

- a diagnostic that appears only with the candidate tree is reported as added;
- one that disappears is reported as removed; unchanged findings are not;
- message wording changes inside the same diagnostic are not a change;
- repeated findings in one file count individually;
- archived and content-hash rows are skipped; missing checkouts are reported;
- ``--strict`` exits 1 only when a repository gains an error.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = REPO_ROOT / "scripts" / "downstream_canary.py"
_spec = importlib.util.spec_from_file_location("downstream_canary", _SCRIPT)
assert _spec is not None and _spec.loader is not None
canary = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("downstream_canary", canary)
_spec.loader.exec_module(canary)

E002 = "models/a.gnn.md: [GNN-E002] Matrix 'A': declared shape 3x3 but the parameterization could not be parsed"


def finding(level: str, code: str, message: str) -> Dict[str, Any]:
    return {"level": level, "code": code, "message": message}


def report(*findings: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ok": not any(f["level"] == "error" for f in findings),
        "findings": list(findings),
    }


def test_new_diagnostic_is_added() -> None:
    diff = canary.diff_reports(
        "r", report(), report(finding("error", "spec-typecheck-failed", E002))
    )
    assert diff.added == [
        ("error", "spec-typecheck-failed", "models/a.gnn.md", "GNN-E002")
    ]
    assert diff.removed == []
    assert diff.gained_error


def test_cleared_diagnostic_is_removed() -> None:
    diff = canary.diff_reports(
        "r", report(finding("error", "spec-typecheck-failed", E002)), report()
    )
    assert diff.removed == [
        ("error", "spec-typecheck-failed", "models/a.gnn.md", "GNN-E002")
    ]
    assert not diff.gained_error


def test_reworded_message_is_not_a_change() -> None:
    reworded = E002.replace("could not be parsed", "is not a literal")
    diff = canary.diff_reports(
        "r",
        report(finding("error", "spec-typecheck-failed", E002)),
        report(finding("error", "spec-typecheck-failed", reworded)),
    )
    assert diff.added == [] and diff.removed == []


def test_repeated_findings_count_individually() -> None:
    one = finding("error", "spec-typecheck-failed", E002)
    diff = canary.diff_reports("r", report(one), report(one, one))
    assert len(diff.added) == 1


def test_warning_gain_is_not_an_error_gain() -> None:
    warn = finding(
        "warning",
        "spec-version-unknown",
        "m.gnn.md: GNNVersionAndFlags declares GNN v2.0.0",
    )
    diff = canary.diff_reports("r", report(), report(warn))
    assert diff.added and not diff.gained_error


def test_active_repos_skip_archived_and_content_hash_rows() -> None:
    registry = {
        "importers": [
            {"repo": "live", "pin": {"kind": "file"}},
            {"repo": "old", "archived": True, "pin": {"kind": "file"}},
            {"repo": "hashes", "pin": {"kind": "content-hash"}},
        ]
    }
    assert canary.active_repos(registry) == ["live"]


def test_find_checkout_accepts_flat_and_org_mirror_layouts(tmp_path: Path) -> None:
    (tmp_path / "flat").mkdir()
    (tmp_path / "PUBLIC" / "nested").mkdir(parents=True)
    assert canary.find_checkout(tmp_path, "flat") == tmp_path / "flat"
    assert canary.find_checkout(tmp_path, "nested") == tmp_path / "PUBLIC" / "nested"
    assert canary.find_checkout(tmp_path, "absent") is None


def test_run_canary_uses_both_trees_and_reports_missing(tmp_path: Path) -> None:
    (tmp_path / "PUBLIC" / "r").mkdir(parents=True)
    base, cand = tmp_path / "base", tmp_path / "cand"
    calls: List[Path] = []

    def runner(src: Path, checkout: Path) -> Dict[str, Any]:
        calls.append(src)
        return (
            report(finding("error", "spec-typecheck-failed", E002))
            if src == cand
            else report()
        )

    diffs = canary.run_canary(["r", "gone"], tmp_path, base, cand, runner)
    assert calls == [base, cand]
    assert [(d.repo, d.status, len(d.added)) for d in diffs] == [
        ("r", "compared", 1),
        ("gone", "missing-checkout", 0),
    ]
    text = canary.render_text(diffs)
    assert "r: +1 -0" in text and "gone: missing-checkout" in text


def test_reader_failure_is_reported_not_raised(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir()

    def runner(src: Path, checkout: Path) -> Dict[str, Any]:
        raise RuntimeError("reader output is not JSON (exit 1)")

    (diff,) = canary.run_canary(["r"], tmp_path, tmp_path, tmp_path, runner)
    assert diff.status == "reader-failed" and "not JSON" in diff.detail


def _src_tree(root: Path) -> Path:
    (root / "gnn").mkdir(parents=True)
    (root / "gnn" / "importers.py").write_text("")
    return root


@pytest.mark.parametrize("strict,expected", [(False, 0), (True, 1)])
def test_main_strict_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool, expected: int
) -> None:
    base, cand = _src_tree(tmp_path / "base"), _src_tree(tmp_path / "cand")
    (tmp_path / "mirror" / "r").mkdir(parents=True)
    registry = tmp_path / "importers.json"
    registry.write_text(
        json.dumps({"importers": [{"repo": "r", "pin": {"kind": "file"}}]})
    )

    def fake_runner(python: str) -> Any:
        def run(src: Path, checkout: Path) -> Dict[str, Any]:
            return (
                report(finding("error", "spec-typecheck-failed", E002))
                if src == cand.resolve()
                else report()
            )

        return run

    monkeypatch.setattr(canary, "subprocess_runner", fake_runner)
    argv = [
        "--mirror",
        str(tmp_path / "mirror"),
        "--baseline-src",
        str(base),
        "--candidate-src",
        str(cand),
    ]
    argv += ["--registry", str(registry)] + (["--strict"] if strict else [])
    assert canary.main(argv) == expected


def test_main_rejects_a_non_gnn_src_tree(tmp_path: Path) -> None:
    good = _src_tree(tmp_path / "good")
    argv = [
        "--mirror",
        str(tmp_path),
        "--baseline-src",
        str(tmp_path / "nope"),
        "--candidate-src",
        str(good),
    ]
    assert canary.main(argv) == 2


def test_main_rejects_an_unknown_repo(tmp_path: Path) -> None:
    good = _src_tree(tmp_path / "good")
    registry = tmp_path / "importers.json"
    registry.write_text(
        json.dumps({"importers": [{"repo": "r", "pin": {"kind": "file"}}]})
    )
    argv = [
        "--mirror",
        str(tmp_path),
        "--baseline-src",
        str(good),
        "--candidate-src",
        str(good),
    ]
    argv += ["--registry", str(registry), "--repo", "other"]
    assert canary.main(argv) == 2
