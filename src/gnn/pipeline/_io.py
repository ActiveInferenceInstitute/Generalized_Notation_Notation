#!/usr/bin/env python3
"""Shared atomic-file primitives for the pipeline module.

Every durable artifact in ``pipeline`` is written through the one atomic
recipe in :mod:`gnn.utils.runtime_safety.atomic_files`. That standard-library
leaf owns the implementation so the run-context snapshot in ``gnn.utils`` can
use it too; this module re-exports the same function objects, so every
``from gnn.pipeline._io import atomic_write_text`` keeps working.
"""

from __future__ import annotations

from gnn.utils.runtime_safety.atomic_files import (
    atomic_write_bytes,
    atomic_write_text,
)

__all__ = ["atomic_write_bytes", "atomic_write_text"]
