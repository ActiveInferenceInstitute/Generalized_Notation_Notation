"""--autonomous runs finish with a real status and summary (core-003)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import gnn.main as orchestrator
from gnn.utils.arguments.pipeline_arguments import PipelineArguments
from tests.pipeline.test_main_wiring import wired_run  # noqa: F401  (fixture)


def _summaries(args: PipelineArguments) -> dict[str, dict[str, Any]]:
    folder = args.output_dir / "00_pipeline_summary"
    return {
        name: json.loads((folder / name).read_text())
        for name in (
            "pipeline_execution_summary.json",
            "current_summary.json",
            "preliminary_summary.json",
        )
    }


def _use_loop(monkeypatch: pytest.MonkeyPatch, loop: Any) -> None:
    monkeypatch.setattr("gnn.pipeline.autonomous.run_autonomous_proposal_loop", loop)


def test_candidates_finish_success(
    wired_run: PipelineArguments,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_loop(monkeypatch, lambda target, output: {"candidate_count": 2})
    wired_run.autonomous = True
    assert orchestrator.main(wired_run) == 0
    for name, summary in _summaries(wired_run).items():
        assert summary["overall_status"] == "SUCCESS", name
        assert summary["autonomous"] == {"candidate_count": 2}


def test_no_candidates_is_recorded_not_running(
    wired_run: PipelineArguments,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exit 0 for zero candidates is pinned by test_run_identity; the summary
    # still leaves RUNNING and carries the warning.
    _use_loop(monkeypatch, lambda target, output: {"candidate_count": 0})
    wired_run.autonomous = True
    assert orchestrator.main(wired_run) == 0
    for name, summary in _summaries(wired_run).items():
        assert summary["overall_status"] == "SUCCESS", name
        assert (
            "Autonomous proposal loop found no candidate models" in summary["warnings"]
        ), name


def test_loop_exception_fails_the_run(
    wired_run: PipelineArguments,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(target: Path, output: Path) -> dict[str, int]:
        raise RuntimeError("proposal loop exploded")

    _use_loop(monkeypatch, boom)
    wired_run.autonomous = True
    assert orchestrator.main(wired_run) == 1
    summary = json.loads(
        (
            wired_run.output_dir
            / "00_pipeline_summary"
            / "pipeline_execution_summary.json"
        ).read_text()
    )
    assert summary["overall_status"] == "FAILED"
    assert "proposal loop exploded" in summary["error"]
