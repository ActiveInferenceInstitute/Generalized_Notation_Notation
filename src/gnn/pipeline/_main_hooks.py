"""Stdlib-only registry allowing ``gnn.main`` monkeypatches without a cycle.

``gnn.pipeline`` owns the orchestrator implementation so it never imports
``gnn.main``. When ``gnn.main`` is imported it registers itself here, so existing
tests that monkeypatch ``gnn.main.<name>`` still intercept internal call sites.
In a fresh interpreter that imports ``gnn.pipeline`` directly without importing
``gnn.main``, :func:`resolve_main_attr` returns the supplied pipeline default.
"""

from __future__ import annotations

from types import ModuleType
from typing import TypeVar, cast

_T = TypeVar("_T")
_REGISTERED_MAIN: ModuleType | None = None


def register_main_module(module: ModuleType) -> None:
    """Register the ``gnn.main`` module namespace for late attribute lookup."""
    global _REGISTERED_MAIN
    _REGISTERED_MAIN = module


def resolve_main_attr(name: str, default: _T) -> _T:
    """Return ``name`` from the registered ``gnn.main`` module, else ``default``."""
    module = _REGISTERED_MAIN
    if module is not None and hasattr(module, name):
        return cast(_T, getattr(module, name))
    return default
