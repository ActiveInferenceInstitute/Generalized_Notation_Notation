"""core-054: the performance profiler reads canonical GNN markdown."""

from __future__ import annotations

from gnn.validation.performance_profiler import PerformanceProfiler

MODEL = """# Tiny model

## GNNSection
Tiny

## ModelName
Tiny

## StateSpaceBlock
A[3,2,type=float]
s[2,1,type=float]
o[3,1,type=int]

## Connections
s>o
A-o
"""


def test_markdown_variables_and_connections_are_profiled() -> None:
    metrics = PerformanceProfiler().profile(MODEL)["metrics"]
    assert metrics["state_block_count"] == 3
    assert metrics["connection_count"] == 2
    assert metrics["total_dimensions"] == 3 + 2 + 2 + 1 + 3 + 1
    assert metrics["max_dimension"] == 3
    assert metrics["computational_complexity"]["bottleneck_block"] == "A"


def test_text_without_gnn_sections_has_no_structure() -> None:
    legacy = "StateSpaceBlock {\n  Name: s\n  Dimensions: 4\n}\n"
    metrics = PerformanceProfiler().profile(legacy)["metrics"]
    assert metrics["state_block_count"] == 0
    assert metrics["connection_count"] == 0
