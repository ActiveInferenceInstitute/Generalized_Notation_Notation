"""Tests for scripts/check_thin_orchestrators.py, the numbered-orchestrator line-cap gate.

The gate runs in ``./run.sh preflight`` and the local-gates workflow. These
fixtures point it at tmp_path trees: files under both caps pass; a file over
the ratchet cap or the 150-line hard cap fails; a missing, malformed or
out-of-range cap file is a gate error rather than a silent pass; an empty
layout fails; and the live tree passes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers import load_module_from_path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_gate() -> ModuleType:
    return load_module_from_path(
        "check_thin_orchestrators",
        REPO_ROOT / "scripts" / "check_thin_orchestrators.py",
    )


def _tree(
    tmp_path: Path, files: dict[str, int], cap: object = {"max_lines": 100}
) -> Path:
    src = tmp_path / "src" / "gnn"
    src.mkdir(parents=True)
    for name, lines in files.items():
        (src / name).write_text("x = 1\n" * lines, encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    if cap is not None:
        text = cap if isinstance(cap, str) else json.dumps(cap)
        (scripts / "thin_orchestrator_caps.json").write_text(text, encoding="utf-8")
    return tmp_path


def _run(gate: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setattr(
        gate, "RATCHET_CAP_FILE", root / "scripts" / "thin_orchestrator_caps.json"
    )
    monkeypatch.setattr(sys, "argv", ["check_thin_orchestrators.py"])
    return int(gate.main())


def test_files_under_both_caps_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path, {"3_gnn.py": 80, "11_render.py": 100})
    assert _run(_load_gate(), root, monkeypatch) == 0
    out = capsys.readouterr().out
    assert "2 orchestrators, max 100 lines" in out
    assert "can be lowered" not in out


def test_ratchet_note_when_files_shrink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path, {"3_gnn.py": 60})
    assert _run(_load_gate(), root, monkeypatch) == 0
    assert "ratchet can be lowered to 60" in capsys.readouterr().out


def test_file_over_ratchet_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path, {"3_gnn.py": 80, "5_type_checker.py": 101})
    assert _run(_load_gate(), root, monkeypatch) == 1
    out = capsys.readouterr().out
    assert "src/gnn/5_type_checker.py: 101 lines (ratchet 100)" in out
    assert "3_gnn.py" not in out


def test_file_over_hard_cap_fails_even_with_high_ratchet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path, {"12_execute.py": 151}, cap={"max_lines": 150})
    assert _run(_load_gate(), root, monkeypatch) == 1
    assert "151 lines (hard cap 150)" in capsys.readouterr().out


def test_non_numbered_files_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _tree(tmp_path, {"3_gnn.py": 10, "main.py": 500})
    assert _run(_load_gate(), root, monkeypatch) == 0


def test_empty_layout_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _tree(tmp_path, {"main.py": 10})
    assert _run(_load_gate(), root, monkeypatch) == 1
    assert "no files match" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("cap", "message"),
    [
        (None, "missing cap file"),
        ("not json", "unreadable cap file"),
        ({"lines": 100}, "unreadable cap file"),
        ({"max_lines": 0}, "outside the sane range"),
        ({"max_lines": 151}, "outside the sane range"),
    ],
)
def test_bad_cap_file_is_a_gate_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: object, message: str
) -> None:
    root = _tree(tmp_path, {"3_gnn.py": 10}, cap=cap)
    with pytest.raises(SystemExit) as excinfo:
        _run(_load_gate(), root, monkeypatch)
    assert message in str(excinfo.value.code)


def test_live_tree_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["check_thin_orchestrators.py"])
    assert _load_gate().main() == 0
