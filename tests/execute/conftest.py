"""Execution fixtures for isolated Julia envelopes and Lean source layouts."""

from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture
def make_lean_checkout() -> Callable[[Path], Path]:
    """Create the GNN source layout inspected before a stubbed bridge call."""

    def checkout(root: Path) -> Path:
        for relative in (
            "__init__.py",
            "schema/__init__.py",
            "extract/__init__.py",
            "extract/pomdp_extractor.py",
        ):
            file = root / "src" / "gnn" / relative
            file.parent.mkdir(exist_ok=True, parents=True)
            file.touch()
        return root

    return checkout


@pytest.fixture
def lean_checkout(
    tmp_path_factory: pytest.TempPathFactory, make_lean_checkout: Callable[[Path], Path]
) -> Path:
    """Keep source fixtures separate from the documents and saved receipts."""
    return make_lean_checkout(tmp_path_factory.mktemp("gnn-source"))


@pytest.fixture
def julia_parse_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide the parse result only for tests with a stubbed Julia envelope."""
    from gnn.security import processor

    def parsed(source: str) -> tuple[bool, str]:
        assert source.strip()
        return True, ""

    monkeypatch.setattr(processor, "_julia_meta_parseall", parsed)
