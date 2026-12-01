"""Tests for analysis/viz_base.py — safe_savefig."""

import os
import stat
from pathlib import Path
from typing import Any

import pytest

import gnn.analysis.viz_base as viz_base


class TestMatplotlibAvailable:
    def test_is_bool(self) -> Any:
        assert isinstance(viz_base.MATPLOTLIB_AVAILABLE, bool)


class TestSavefigReal:
    def test_returns_none_when_unavailable(self, tmp_path: Any) -> Any:
        """Test fallback behavior if matplotlib is physically disabled."""
        if not viz_base.MATPLOTLIB_AVAILABLE:
            result = viz_base.safe_savefig(tmp_path / "out.png")
            assert result is None

    def test_returns_string_path_on_success(self, tmp_path: Any) -> Any:
        """Test saving a real figure."""
        if not viz_base.MATPLOTLIB_AVAILABLE:
            raise AssertionError("Matplotlib not available")

        fig, ax = viz_base.plt.subplots()
        ax.plot([0, 1], [0, 1])

        out = tmp_path / "fig.png"
        result = viz_base.safe_savefig(out)
        assert result == str(out)
        assert out.exists()

    def test_parent_directory_created(self, tmp_path: Any) -> Any:
        """Test parent directory creation."""
        if not viz_base.MATPLOTLIB_AVAILABLE:
            raise AssertionError("Matplotlib not available")

        fig, ax = viz_base.plt.subplots()
        ax.plot([0, 1])

        nested = tmp_path / "a" / "b" / "fig.png"
        viz_base.safe_savefig(nested)
        assert nested.parent.exists()
        assert nested.exists()

    def test_returns_none_on_savefig_failure(self, tmp_path: Any) -> Any:
        """A path whose parent is a regular file fails with OSError for any user.

        A read-only directory does not fail for a superuser, so the failure is
        produced by a parent that cannot be a directory.
        """
        if not viz_base.MATPLOTLIB_AVAILABLE:
            raise AssertionError("Matplotlib not available")

        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        fig, ax = viz_base.plt.subplots()
        ax.plot([0, 1])

        out = blocker / "fig.png"
        result = viz_base.safe_savefig(out)
        assert result is None
        assert not out.exists()
