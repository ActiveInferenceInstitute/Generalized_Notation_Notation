"""Split a GNN file into its ``---``-separated model blocks (spec section 6).

Shared by :class:`gnn.parsers.markdown_parser.MarkdownGNNParser`,
``gnn validate`` and :mod:`gnn.multimodel` (which re-exports
:func:`split_models`).
"""

import logging
import re
from typing import List

logger = logging.getLogger(__name__)

# Horizontal rule separator between models (must be on its own line)
_MODEL_SEPARATOR = re.compile(r"^\s*---+\s*$", re.MULTILINE)


def split_models(content: str) -> List[str]:
    """
    Split a GNN file into individual model blocks.

    Models are separated by `---` horizontal rules. The first block
    may contain YAML front-matter (handled separately by frontmatter.py).

    If there's only one model (no separators beyond optional front-matter),
    returns a single-element list.

    Args:
        content: Full file content.

    Returns:
        List of model content strings.
    """
    # Strip optional front-matter first
    stripped = content
    try:
        from gnn.parsers.frontmatter import has_frontmatter, parse_frontmatter

        if has_frontmatter(content):
            _, stripped = parse_frontmatter(content)
    except ImportError as e:
        logger.debug("Frontmatter module not available: %s", e)

    # Split on horizontal rules
    blocks = _MODEL_SEPARATOR.split(stripped)

    # Filter empty blocks
    models = [b.strip() for b in blocks if b.strip()]

    if len(models) > 1:
        logger.info(f"📄 Multi-model file: {len(models)} models found")
    else:
        logger.debug("Single-model file")

    return models
