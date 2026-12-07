"""core-006: the run-wide deadline and step dispatch resolve step budgets alike.

Before the fix the run deadline summed plain ``get_step_timeout`` values and
hard-coded 600 s per model for step 13, so ``GNN_STEP_TIMEOUT_13`` or
``llm.timeout_seconds`` larger than that was silently clamped at dispatch.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from gnn.pipeline.run_context import build_run_context
from gnn.pipeline.step_timeouts import get_step_timeout, resolve_step_timeout


def _context(tmp_path: Path, steps, config=None, **kwargs):
    source = tmp_path / "input"
    source.mkdir(parents=True, exist_ok=True)
    (source / "model.md").write_text("## ModelName\nm\n")
    return build_run_context(
        source, tmp_path / "output", "budget-run", steps, config or {}, **kwargs
    )


def _remaining(context) -> float:
    return context.deadline_monotonic - time.monotonic()


def test_env_override_for_step_13_reaches_run_budget_and_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNN_STEP_TIMEOUT_13", "3000")
    context = _context(tmp_path, [3, 13])

    assert _remaining(context) >= 3000
    dispatched = resolve_step_timeout(
        "13_llm.py",
        input_config=context.input_config,
        llm_model_count=len(context.selected_models(13)),
    )
    assert dispatched == 3000
    assert context.bounded_timeout(dispatched) == 3000


def test_llm_timeout_seconds_reaches_run_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GNN_STEP_TIMEOUT_13", raising=False)
    config = {"llm": {"timeout_seconds": 2500}}
    context = _context(tmp_path, [3, 13], config)

    assert _remaining(context) >= 2500
    dispatched = resolve_step_timeout(
        "13_llm.py", input_config=context.input_config, llm_model_count=1
    )
    assert context.bounded_timeout(dispatched) == 2500


def test_defaults_unchanged_without_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("GNN_STEP_TIMEOUT_3", "GNN_STEP_TIMEOUT_13", "GNN_STEP_TIMEOUT_SCALE"):
        monkeypatch.delenv(key, raising=False)
    before = time.monotonic()
    context = _context(tmp_path, [3, 13])
    after = time.monotonic()

    # One model selected for step 13 -> 600 s, plus step 3's declared budget.
    expected = get_step_timeout("3_gnn.py") + 600
    assert before + expected <= context.deadline_monotonic <= after + expected


def test_comprehensive_budget_reaches_run_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GNN_STEP_TIMEOUT_2", raising=False)
    monkeypatch.delenv("GNN_STEP_TIMEOUT_SCALE", raising=False)
    default = get_step_timeout("2_tests.py")
    comprehensive = get_step_timeout("2_tests.py", comprehensive=True)
    assert comprehensive > default

    # Step 3 adds slack so the bound is not eroded by elapsed time.
    context = _context(tmp_path, [2, 3], comprehensive=True)

    assert _remaining(context) > default
    assert context.bounded_timeout(comprehensive) == comprehensive


def test_without_run_context_step_13_uses_declared_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GNN_STEP_TIMEOUT_13", raising=False)
    assert resolve_step_timeout("13_llm.py") == get_step_timeout("13_llm.py")
