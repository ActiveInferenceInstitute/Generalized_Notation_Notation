"""Discovery contract for the type checker (TO-DO: .gnn discovery gap).

The parser stack registers multiple spec extensions via
``get_supported_gnn_extensions()``, but the type checker's discovery used to
hardcode ``rglob("*.md")`` — a directory holding only a valid ``.gnn`` file
reported "No GNN files found". Discovery now walks every registered
non-binary extension; these tests pin that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gnn.parsers.common import get_supported_gnn_extensions
from gnn.type_checker.checking.core import GNNTypeChecker

MINIMAL_SPEC = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Discovery Probe

## StateSpaceBlock
s[2,1,type=float]
o[2,1,type=int]

## Connections
s-o

## Footer
Discovery Probe
"""


def test_supported_extensions_include_md_and_gnn() -> None:
    extensions = get_supported_gnn_extensions(include_binary_pickle=False)
    assert ".md" in extensions
    assert ".gnn" in extensions
    assert ".pickle" not in extensions


def test_type_checker_discovers_gnn_extension(tmp_path: Path) -> None:
    """A directory holding only a .gnn spec is discovered (not ignored)."""
    (tmp_path / "probe.gnn").write_text(MINIMAL_SPEC, encoding="utf-8")
    checker = GNNTypeChecker()
    discovered = checker._discover_gnn_files(tmp_path)
    assert [p.name for p in discovered] == ["probe.gnn"]


def test_type_checker_discovers_mixed_extensions(tmp_path: Path) -> None:
    """.md and .gnn specs in one directory are both discovered."""
    (tmp_path / "a.md").write_text(MINIMAL_SPEC, encoding="utf-8")
    (tmp_path / "b.gnn").write_text(MINIMAL_SPEC, encoding="utf-8")
    checker = GNNTypeChecker()
    discovered = checker._discover_gnn_files(tmp_path)
    assert sorted(p.name for p in discovered) == ["a.md", "b.gnn"]


def test_type_checker_ignores_binary_pickle_specs(tmp_path: Path) -> None:
    """.pickle specs are excluded from discovery — they are not type-checked."""
    (tmp_path / "probe.pickle").write_text(MINIMAL_SPEC, encoding="utf-8")
    checker = GNNTypeChecker()
    assert checker._discover_gnn_files(tmp_path) == []


def test_type_checker_ignores_repository_documentation(tmp_path: Path) -> None:
    """Common Markdown documentation names are not treated as model specs."""
    (tmp_path / "README.md").write_text(MINIMAL_SPEC, encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text(MINIMAL_SPEC, encoding="utf-8")
    (tmp_path / "probe.gnn").write_text(MINIMAL_SPEC, encoding="utf-8")

    checker = GNNTypeChecker()

    assert [path.name for path in checker._discover_gnn_files(tmp_path)] == [
        "probe.gnn"
    ]


def test_injected_selection_is_validated_inside_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a run the checker validates the injected selection only."""
    from types import SimpleNamespace

    from gnn.utils.runtime_safety import run_context

    (tmp_path / "unselected.md").write_text(MINIMAL_SPEC, encoding="utf-8")
    selected = tmp_path / "view" / "probe.gnn"
    selected.parent.mkdir()
    selected.write_text(MINIMAL_SPEC, encoding="utf-8")
    context = SimpleNamespace(deadline_monotonic=None, selected_models=lambda step: ())
    monkeypatch.setattr(run_context, "current_run_context", lambda: context)
    calls: list[tuple[Path, int, tuple[str, ...]]] = []

    def select_sources(
        target_dir: Path, step_number: int, *, extensions: Any = None
    ) -> list[Path]:
        calls.append((target_dir, step_number, tuple(extensions)))
        return [selected]

    outcome = GNNTypeChecker().validate_gnn_files_outcome(
        tmp_path, tmp_path / "out", select_sources=select_sources
    )
    assert calls == [
        (tmp_path, 5, tuple(get_supported_gnn_extensions(include_binary_pickle=False)))
    ]
    summary = (tmp_path / "out" / "type_check_results.json").read_text()
    assert "probe.gnn" in summary and "unselected.md" not in summary
    assert outcome.exit_code in (0, 2)


def test_standalone_runs_ignore_an_injected_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a run context the checker discovers the directory itself."""
    from gnn.utils.runtime_safety import run_context

    (tmp_path / "probe.gnn").write_text(MINIMAL_SPEC, encoding="utf-8")
    monkeypatch.setattr(run_context, "current_run_context", lambda: None)

    def select_sources(*args: Any, **kwargs: Any) -> list[Path]:
        raise AssertionError("standalone discovery must not consult a selection")

    GNNTypeChecker().validate_gnn_files(
        tmp_path, tmp_path / "out", select_sources=select_sources
    )
    summary = (tmp_path / "out" / "type_check_results.json").read_text()
    assert "probe.gnn" in summary


def test_processing_reexports_the_model_source_rule() -> None:
    import gnn.processing.discovery as discovery
    from gnn.utils import model_sources

    for name in model_sources.__all__:
        assert getattr(discovery, name) is getattr(model_sources, name), name
