"""Defensive dispatch checks with inert input and no native programs."""

from pathlib import Path
from typing import Any

import pytest

from gnn.execute import executor, preconditions
from gnn.execute.security_gate import check_script_allowed
from gnn.frameworks import ALL_FRAMEWORKS
from gnn.security import processor


@pytest.fixture(autouse=True)
def forbid_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests independent of optional runtimes and hardware."""

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Admission tests must stop before any probe or execution")

    monkeypatch.delenv("GNN_ALLOW_UNSAFE_EXEC", raising=False)
    monkeypatch.setattr(processor, "_julia_meta_parseall", forbidden)
    monkeypatch.setattr(processor.subprocess, "Popen", forbidden)
    monkeypatch.setattr(executor, "run_subprocess_envelope", forbidden)
    monkeypatch.setattr(executor, "get_available_hardware", forbidden)
    monkeypatch.setattr(preconditions, "script_readiness", forbidden)


@pytest.mark.parametrize("framework", ALL_FRAMEWORKS)
def test_dispatch_refuses_unrendered_input(tmp_path: Path, framework: str) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("# model notes\n", encoding="utf-8")
    runner = executor.GNNExecutor(output_dir=str(tmp_path / "out"))
    result = runner.execute_gnn_model(str(source), framework)
    assert result["success"] is False
    if framework == "pymdp":
        assert result["skipped"] is True
        assert result["error_type"] == "RenderedScriptRequired"
    else:
        assert result["error_type"] == "SecurityGateBlocked"
        assert result["security_findings"][0]["detection_method"] == "file_type_policy"


@pytest.mark.parametrize(
    ("framework", "suffix"),
    [
        ("jax", ".md"),
        ("jax", ".lean"),
        ("jax", ".jl"),
        ("rxinfer", ".py"),
        ("activeinference_jl", ".py"),
        ("lean", ".py"),
        ("stan", ".R"),
    ],
)
def test_dispatch_checks_language_before_scanning(
    tmp_path: Path, framework: str, suffix: str
) -> None:
    source = tmp_path / f"notes{suffix}"
    source.write_text("# model notes\n", encoding="utf-8")
    runner = executor.GNNExecutor(output_dir=str(tmp_path / "out"))
    result = runner.execute_gnn_model(str(source), framework)
    assert result["error_type"] == "SecurityGateBlocked"


def test_supported_inputs_have_separate_admission(tmp_path: Path) -> None:
    source = tmp_path / "model.py"
    source.write_text("prior = 0.5\n", encoding="utf-8")
    assert check_script_allowed(source, expected_suffix=".py")["ok"] is True
    doc = tmp_path / "model.md"
    doc.write_text("## GNNSection\n\n```gnn\nS: [0.5, 0.5]\n```\n", encoding="utf-8")
    assert check_script_allowed(doc, expected_suffix=".md")["ok"] is True
    assert check_script_allowed(doc)["ok"] is False
    legacy = doc.with_suffix(".lean")
    legacy.write_bytes(doc.read_bytes())
    assert check_script_allowed(legacy, expected_suffix=".lean")["ok"] is True
    assert check_script_allowed(legacy)["ok"] is False
    runner = executor.GNNExecutor(output_dir=str(tmp_path / "out"))
    result = runner.execute_gnn_model(str(doc), "pymdp")
    assert result["error_type"] == "RenderedScriptRequired"


_COMPLETE_SCAN = {
    "ok": True,
    "scanned": True,
    "decision": "allow",
    "blocked": [],
    "findings": [],
    "block_on": "high",
}


@pytest.mark.parametrize(
    "verdict",
    [
        None,
        {},
        {"ok": True},
        _COMPLETE_SCAN | {"scanned": False},
        _COMPLETE_SCAN | {"ok": 1},
        _COMPLETE_SCAN | {"decision": "unknown"},
        _COMPLETE_SCAN | {"blocked": None},
        _COMPLETE_SCAN | {"findings": [{}]},
        _COMPLETE_SCAN | {"findings": [{"severity": "high"}]},
        _COMPLETE_SCAN | {"block_on": "unknown"},
    ],
)
def test_incomplete_or_inconsistent_scans_refuse_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdict: Any
) -> None:
    monkeypatch.setattr(processor, "scan_script_for_execution", lambda _: verdict)
    for name, content in [
        ("model.py", "prior = 0.5\n"),
        ("model.md", "```python\nprior = 0.5\n```\n"),
        ("model.lean", "```python\nprior = 0.5\n```\n"),
    ]:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        assert check_script_allowed(path, expected_suffix=path.suffix)["ok"] is False


def test_scanner_error_refuses_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(_: Path) -> None:
        raise OSError("scanner unavailable")

    source = tmp_path / "model.py"
    source.write_text("prior = 0.5\n", encoding="utf-8")
    monkeypatch.setattr(processor, "scan_script_for_execution", unavailable)
    result = check_script_allowed(source, expected_suffix=".py")
    assert result["error_type"] == "SecurityGateBlocked"


def test_advisory_julia_result_does_not_authorize_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.jl"
    source.write_text("prior = 0.5\n", encoding="utf-8")
    monkeypatch.setattr(processor, "_julia_meta_parseall", lambda _: None)
    receipt = processor.scan_script_for_execution(source)
    assert receipt["scanned"] is False and receipt["ok"] is False
    assert receipt["blocked"][0]["detection_method"] == "julia_parse_unavailable"
    assert check_script_allowed(source, expected_suffix=".jl")["ok"] is False


def test_rxinfer_config_gates_the_committed_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[Path] = []

    def inconclusive(path: Path) -> None:
        recorded.append(path)

    config = tmp_path / "example.toml"
    config.write_text("[model]\n", encoding="utf-8")
    monkeypatch.setattr(processor, "scan_script_for_execution", inconclusive)
    runner = executor.GNNExecutor(output_dir=str(tmp_path / "out"))
    result = runner.execute_gnn_model(str(config), "rxinfer")
    assert result["error_type"] == "SecurityGateBlocked"
    assert recorded == [
        Path(executor.__file__).parent / "rxinfer" / "rxinfer_runner.jl"
    ]
