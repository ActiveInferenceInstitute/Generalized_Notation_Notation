#!/usr/bin/env python3
"""Canonical default pipeline paths (standard library only).

``gnn.pipeline.config`` re-exports these names, and the lazy package root
uses them as the ``PipelineOrchestrator``/``PipelineStep`` defaults, so the
package imports without loading the configuration stack.
"""

DEFAULT_TARGET_DIR = "input/gnn_files"
DEFAULT_OUTPUT_DIR = "output"

__all__ = ["DEFAULT_OUTPUT_DIR", "DEFAULT_TARGET_DIR"]
