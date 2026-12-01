"""Which files in a model directory are maintained GNN model sources.

Repository documentation that shares a model's suffix (``README.md``,
``AGENTS.md``, ...) and template or example sources are not models.
:func:`is_model_source_path` is the one filename rule every discovery path
applies: the pipeline's run planning and step discovery, and the standalone
directory discovery of the type checker and the resource estimator. It lives
in this standard-library leaf so the reader layer can apply it without
importing ``gnn.processing``; ``gnn.processing.discovery`` re-exports the same
objects.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "NON_MODEL_MARKDOWN_FILENAMES",
    "NON_MODEL_MARKDOWN_SUFFIXES",
    "is_model_source_path",
]

NON_MODEL_MARKDOWN_FILENAMES = {
    "agents.md",
    "changelog.md",
    "contributing.md",
    "index.md",
    "license.md",
    "readme.md",
}
NON_MODEL_MARKDOWN_SUFFIXES = (
    ".example.md",
    ".template.md",
)


def is_model_source_path(file_path: Path) -> bool:
    """Return True when a path is a maintained GNN model source."""
    name = file_path.name.lower()
    if name in NON_MODEL_MARKDOWN_FILENAMES:
        return False
    return not any(name.endswith(suffix) for suffix in NON_MODEL_MARKDOWN_SUFFIXES)
