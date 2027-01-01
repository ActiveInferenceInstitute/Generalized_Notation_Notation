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

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "NON_MODEL_MARKDOWN_FILENAMES",
    "NON_MODEL_MARKDOWN_SUFFIXES",
    "has_model_source_with_suffixes",
    "is_model_source_path",
    "model_artifact_stems",
    "recorded_artifact_stem",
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


def has_model_source_with_suffixes(root: Path, suffixes: Iterable[str]) -> bool:
    """Check whether any discovered path uses one of the supplied suffixes."""
    return any(
        is_model_source_path(path)
        for suffix in suffixes
        for path in root.rglob(f"*{suffix}")
    )


def model_artifact_stems(root: Path, sources: Iterable[Path]) -> dict[Path, str]:
    """Keep unique stems and distinguish colliding source paths on any platform."""

    def portable_key(stem: str) -> str:
        return unicodedata.normalize("NFC", stem).casefold()

    paths = sorted(sources)
    counts = Counter(portable_key(path.stem) for path in paths)
    stems = {
        path: path.stem
        for path in paths
        if counts[portable_key(path.stem)] == 1 and path.stem not in {".", ".."}
    }
    reserved = {portable_key(stem) for stem in stems.values()}
    for path in paths:
        if path in stems:
            continue
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256(relative.encode()).hexdigest()[:12]
        label = re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)[:48]
        stem = f"{label}-{digest}"
        suffix = 1
        while portable_key(stem) in reserved:
            stem = f"{label}-{digest}-{suffix}"
            suffix += 1
        stems[path] = stem
        reserved.add(portable_key(stem))
    return stems


def recorded_artifact_stem(value: Any) -> Optional[str]:
    """Accept the portable override stored for colliding standalone sources."""
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value):
        return value
    return None
