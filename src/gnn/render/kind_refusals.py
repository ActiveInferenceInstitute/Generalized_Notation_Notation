"""Model kinds a renderer refuses beyond its declared capabilities.

``gnn.render.framework_registry`` declares each frame's render dimensions,
which gate continuous, composed and nonstationary families for every frame.
Two renderers additionally refuse discrete families their mapping does not
express: bnlearn's source filtering needs a stationary finite model (flat or
factored), and the experimental THRML mapping has no hierarchical, learning
or switching semantics. Both renderers read :data:`RENDER_REFUSED_MODEL_KINDS`
when they refuse, so the declaration and the refusal cannot drift, and
``gnn.capabilities`` reads it to report admission. A frame absent from the
table refuses no kind beyond its dimensions.

Values are ``gnn.extract.model_kinds.ModelKind`` values. Each frame in the
table is also a declared refusal class
(``gnn.render.execution_contracts.REFUSAL_CLASSES``), and its renderer refuses
with that ``unsupported-<frame>:`` prefix. This module imports only the
standard library.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

__all__ = ["RENDER_REFUSED_MODEL_KINDS", "refused_model_kinds"]

RENDER_REFUSED_MODEL_KINDS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "bnlearn": frozenset(
            {
                "multi_agent",
                "hybrid",
                "hierarchical",
                "continuous",
                "nonstationary",
                "learning",
                "structural",
            }
        ),
        "thrml": frozenset(
            {
                "continuous",
                "hybrid",
                "nonstationary",
                "hierarchical",
                "learning",
                "structural",
            }
        ),
    }
)


def refused_model_kinds(framework: str) -> frozenset[str]:
    """Return the model-kind values *framework*'s renderer refuses outright."""
    return RENDER_REFUSED_MODEL_KINDS.get(framework, frozenset())
