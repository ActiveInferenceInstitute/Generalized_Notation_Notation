"""Compatibility facade re-exporting THRML execution result validation.

The implementation lives in :mod:`gnn.execute.thrml.result_adapter` so Step 12
(``gnn.execute``) does not import upward into Step 16 (``gnn.analysis``).
Every public symbol here is the exact same object.
"""

from __future__ import annotations

from gnn.execute.thrml.result_adapter import THRML_VERSION, adapt_result

__all__ = ["THRML_VERSION", "adapt_result"]
