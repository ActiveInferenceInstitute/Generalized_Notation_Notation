"""Pin behavior of the resource estimator, CLI, and MCP integration.

Covers: the ``## Time`` section classification (replacing the old
``"Dynamic" if 't' in content`` bug), registered-extension discovery in
the estimator, the CLI end-to-end path that previously crashed with
``KeyError: 'is_valid'``, and MCP strict-mode passthrough.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn.type_checker.estimation.estimator import GNNResourceEstimator
from gnn.type_checker.mcp import validate_single_gnn_file_mcp

_STATIC = """## GNNSection
ActInfPOMDP

## ModelName
TimeProbe

## StateSpaceBlock
s[2,1,type=float]

## Time
Static
"""

_DYNAMIC = """## GNNSection
ActInfPOMDP

## ModelName
TimeProbe

## StateSpaceBlock
s[2,1,type=float]

## Time
Dynamic
"""

_HIER = """## GNNSection
ActInfPOMDP

## ModelName
TimeProbe

## StateSpaceBlock
s[2,1,type=float]

## Time
Hierarchical
"""

# A spec whose StateSpaceBlock declaration comment claims canonical B
# axis order while the InitialParameterization comment claims the old
# layout — a [GNN-E002] contradiction.
_B_CONTRADICTION = """## GNNSection
ActInfPOMDP

## ModelName
BOrientation

## StateSpaceBlock
B[2,2,2]  # B[next_state, prev_state, action]
s[2,1,type=float]

## InitialParameterization
# rows are previous states, columns are next states
B={
  ( (0.95, 0.05), (0.05, 0.95) ),
  ( (0.05, 0.95), (0.95, 0.05) )
}

## Connections
s-s

## Footer
BOrientation
"""


# --- estimator time-spec classification ------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [(_STATIC, "Static"), (_DYNAMIC, "Dynamic"), (_HIER, "Hierarchical")],
)
def test_estimator_classifies_time_from_section(
    tmp_path: Path, content: str, expected: str
) -> None:
    path = tmp_path / "probe.gnn"
    path.write_text(content, encoding="utf-8")
    result = GNNResourceEstimator().estimate_from_file(str(path))
    assert result["model_info"]["time_spec"] == expected


def test_estimator_time_spec_ignores_stray_t_in_prose(tmp_path: Path) -> None:
    # The old ``"Dynamic" if 't' in content`` test was true for any spec
    # containing the letter "t"; the section-scoped classifier must not
    # regress to that.
    content = "## StateSpaceBlock\ns[2,1,type=float]\n## Time\nStatic\n## Notes\ntalk\n"
    path = tmp_path / "probe.gnn"
    path.write_text(content, encoding="utf-8")
    result = GNNResourceEstimator().estimate_from_file(str(path))
    assert result["model_info"]["time_spec"] == "Static"


# --- estimator registered-extension discovery ------------------------------


def test_estimator_directory_estimates_gnn_extension(tmp_path: Path) -> None:
    (tmp_path / "probe.gnn").write_text(_STATIC, encoding="utf-8")
    results = GNNResourceEstimator().estimate_from_directory(str(tmp_path))
    assert len(results) == 1
    only = next(iter(results))
    assert only.endswith("probe.gnn")
    assert "error" not in results[only]


def test_estimator_directory_ignores_pickle_specs(tmp_path: Path) -> None:
    (tmp_path / "probe.gnn").write_text(_STATIC, encoding="utf-8")
    (tmp_path / "data.pickle").write_text("not a spec", encoding="utf-8")
    results = GNNResourceEstimator().estimate_from_directory(str(tmp_path))
    assert all(not k.endswith(".pickle") for k in results)
    assert len(results) == 1


# --- CLI end-to-end (previously crashed with KeyError: 'is_valid') ---------


def test_cli_valid_file_writes_reports_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn.type_checker.cli import main

    spec = tmp_path / "probe.gnn"
    spec.write_text(_STATIC, encoding="utf-8")
    out = tmp_path / "out" / "type_check"

    monkeypatch.setenv("GNN_TYPE_CHECKER_ALLOW_ANY_OUTPUT_DIR", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    exit_code = main([str(spec), "--output-dir", str(out)])
    assert exit_code == 0

    # Per-file markdown report renders without KeyError and shows VALID.
    md = (out / "reports" / "probe_type_check.md").read_text(encoding="utf-8")
    assert "Type Check Report: probe" in md
    assert "VALID" in md

    # CSV artifacts carry structured data (variables_table, section matrix).
    variables_csv = (out / "artifacts" / "variables_table.csv").read_text(
        encoding="utf-8"
    )
    assert "probe.gnn" in variables_csv
    assert "s" in variables_csv

    presence = (out / "artifacts" / "section_presence_matrix.csv").read_text(
        encoding="utf-8"
    )
    assert "StateSpaceBlock" in presence
    assert "probe.gnn" in presence


def test_cli_rejects_forbidden_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn.type_checker.cli import main

    spec = tmp_path / "probe.gnn"
    spec.write_text(_STATIC, encoding="utf-8")
    # ``output`` is a forbidden base dir; the CLI must refuse with exit 1.
    monkeypatch.delenv("GNN_TYPE_CHECKER_ALLOW_ANY_OUTPUT_DIR", raising=False)
    exit_code = main([str(spec), "--output-dir", "output"])
    assert exit_code == 1


# --- MCP strict-mode passthrough -------------------------------------------


def test_mcp_single_file_strict_passthrough(tmp_path: Path) -> None:
    path = tmp_path / "strict.gnn"
    path.write_text(_B_CONTRADICTION, encoding="utf-8")

    loose = validate_single_gnn_file_mcp(str(path), strict=False)
    strict = validate_single_gnn_file_mcp(str(path), strict=True)

    assert loose["success"] is True
    assert loose["validation_result"]["valid"] is True
    assert strict["success"] is False
    assert strict["validation_result"]["valid"] is False
    assert any("[GNN-E002]" in e for e in strict["validation_result"]["errors"])


def test_mcp_single_file_valid_spec(tmp_path: Path) -> None:
    path = tmp_path / "ok.gnn"
    path.write_text(_STATIC, encoding="utf-8")
    result = validate_single_gnn_file_mcp(str(path))
    assert result["success"] is True
    assert result["validation_result"]["valid"] is True


@pytest.mark.parametrize("raw", ["0", "false", "no", ""])
def test_cli_allow_any_output_dir_env_is_parsed_strictly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """``=0``/``=false`` must not enable the test/dev output-dir override."""
    from gnn.type_checker.cli import main

    spec = tmp_path / "probe.gnn"
    spec.write_text(_STATIC, encoding="utf-8")
    monkeypatch.setenv("GNN_TYPE_CHECKER_ALLOW_ANY_OUTPUT_DIR", raw)
    assert main([str(spec), "--output-dir", str(tmp_path / "elsewhere")]) == 1


def test_cli_empty_directory_warns_instead_of_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No files is a warning (exit 2), not a ZeroDivisionError."""
    from gnn.type_checker.cli import main

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("GNN_TYPE_CHECKER_ALLOW_ANY_OUTPUT_DIR", "1")
    assert main([str(empty), "--output-dir", str(tmp_path / "type_check")]) == 2


def test_summary_markdown_report_handles_no_files() -> None:
    from gnn.type_checker.output_utils import summary_markdown_report

    assert "Success Rate**: 0.0%" in summary_markdown_report({})


def test_cli_recursive_flag_controls_directory_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn.type_checker.cli import main

    nested = tmp_path / "models" / "sub"
    nested.mkdir(parents=True)
    (nested / "probe.gnn").write_text(_STATIC, encoding="utf-8")
    monkeypatch.setenv("GNN_TYPE_CHECKER_ALLOW_ANY_OUTPUT_DIR", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    flat_out = tmp_path / "flat" / "type_check"
    assert main([str(tmp_path / "models"), "--output-dir", str(flat_out)]) == 2

    deep_out = tmp_path / "deep" / "type_check"
    args = [str(tmp_path / "models"), "--output-dir", str(deep_out), "--recursive"]
    assert main(args) == 0
    assert (deep_out / "reports" / "probe_type_check.md").exists()


def test_cli_direct_run_log_format_is_valid(tmp_path: Path) -> None:
    """``python -m gnn.type_checker.cli`` must not emit logging-format errors."""
    import subprocess
    import sys

    spec = tmp_path / "probe.gnn"
    spec.write_text(_STATIC, encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gnn.type_checker.cli",
            str(spec),
            "--output-dir",
            str(tmp_path / "type_check"),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**__import__("os").environ, "MPLBACKEND": "Agg"},
    )
    assert result.returncode == 0, result.stderr
    assert "Logging error" not in result.stderr
    assert "Type Checker CLI starting" in result.stdout
