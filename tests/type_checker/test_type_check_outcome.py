"""``validate_gnn_files`` returns a typed outcome that still reads like its sentinel.

Callers that compared the old ``True`` / ``2`` / ``False`` return value with
``==`` or tested its truth keep working; the pipeline runner maps the outcome
to the same exit codes.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from gnn.type_checker import GNNTypeChecker, TypeCheckOutcome
from gnn.utils.errors.error_handling import coerce_step_exit_code


@pytest.mark.parametrize(
    ("outcome", "sentinel", "exit_code", "truthy"),
    [
        (TypeCheckOutcome.PASSED, True, 0, True),
        (TypeCheckOutcome.WARNINGS, 2, 2, True),
        (TypeCheckOutcome.FAILED, False, 1, False),
    ],
)
def test_outcome_reads_like_its_sentinel(
    outcome: TypeCheckOutcome, sentinel: bool | int, exit_code: int, truthy: bool
) -> None:
    assert outcome.sentinel is sentinel
    assert outcome == sentinel
    assert bool(outcome) is truthy is bool(sentinel)
    assert hash(outcome) == hash(sentinel)
    assert outcome.exit_code == exit_code
    assert coerce_step_exit_code(outcome) == exit_code
    assert outcome.succeeded is (outcome is TypeCheckOutcome.PASSED)
    assert TypeCheckOutcome.from_sentinel(sentinel) is outcome
    assert TypeCheckOutcome.from_sentinel(outcome) is outcome


def test_outcomes_differ_from_other_sentinels() -> None:
    assert TypeCheckOutcome.PASSED != False  # noqa: E712
    assert TypeCheckOutcome.PASSED != 2
    assert TypeCheckOutcome.WARNINGS != True  # noqa: E712
    assert TypeCheckOutcome.FAILED != TypeCheckOutcome.WARNINGS
    assert TypeCheckOutcome.PASSED != "passed"


@pytest.mark.parametrize("value", [False, 0, None, 1, 2.0, "2"])
def test_untyped_values_other_than_true_and_two_fail(value: object) -> None:
    assert TypeCheckOutcome.from_sentinel(value) is TypeCheckOutcome.FAILED


def test_directory_run_returns_typed_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "gnn.type_checker.visualizer.generate_all_visualizations",
        lambda *_args, **_kwargs: [],
    )
    empty = GNNTypeChecker().validate_gnn_files(tmp_path, tmp_path / "out")
    assert empty is TypeCheckOutcome.WARNINGS
    assert empty == 2


def test_step_dispatch_returns_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "src" / "gnn" / "5_type_checker.py"
    spec = importlib.util.spec_from_file_location("step5_type_checker", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        "gnn.type_checker.visualizer.generate_all_visualizations",
        lambda *_args, **_kwargs: [],
    )
    code = module._type_check_dispatch(
        tmp_path, tmp_path / "out", logging.getLogger("step5-test")
    )
    assert code == 2 and type(code) is int
