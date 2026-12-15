"""Checkout fixtures for exercising the Lean runner with either import layout."""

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
