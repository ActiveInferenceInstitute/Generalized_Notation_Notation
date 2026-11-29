"""Benchmark aggregation for Step 12 repeated executions."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gnn.execute.processor import _aggregate_benchmark_samples


def test_aggregate_single_sample_has_zero_std() -> None:
    agg = _aggregate_benchmark_samples([1.5])
    assert agg["execution_time"] == pytest.approx(1.5)
    assert agg["execution_time_mean"] == pytest.approx(1.5)
    assert agg["execution_time_std"] == 0.0
    assert agg["execution_time_samples"] == [1.5]


def test_aggregate_median_and_population_std() -> None:
    import statistics

    samples: list[Any] = [1.0, 2.0, 10.0]
    agg = _aggregate_benchmark_samples(samples)
    assert agg["execution_time"] == pytest.approx(2.0)
    assert agg["execution_time_mean"] == pytest.approx(statistics.mean(samples))
    assert agg["execution_time_std"] == pytest.approx(statistics.pstdev(samples))


@pytest.mark.parametrize("wall_clock_shift", [-3600, 3600])
def test_repeats_measure_monotonic_duration(
    wall_clock_shift: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn.execute.processor import single

    before = datetime(2026, 1, 1)
    wall_ticks = iter([before, before + timedelta(seconds=wall_clock_shift)] * 2)

    class WallClock:
        now = staticmethod(wall_ticks.__next__)

    ticks = iter([1.0, 1.25, 2.0, 2.75])
    monkeypatch.setattr(single, "datetime", WallClock, raising=False)
    monkeypatch.setattr(single, "perf_counter", ticks.__next__, raising=False)
    script = tmp_path / "fixture" / "unknown" / "sim.py"
    script.parent.mkdir(parents=True)
    script.write_text('print("benchmark fixture")\n', encoding="utf-8")

    result = single.execute_single_script(
        {
            "name": script.name,
            "path": script,
            "framework": "unknown",
            "executor": sys.executable,
        },
        tmp_path / "result",
        False,
        logging.getLogger(__name__),
        timeout=10,
        execution_benchmark_repeats=2,
    )

    assert result["success"] is True, result
    assert result["execution_time_samples"] == [0.25, 0.75]
    assert result["execution_time"] == 0.5
