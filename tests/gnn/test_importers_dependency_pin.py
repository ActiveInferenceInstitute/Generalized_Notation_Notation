"""Dependency pins: GNN pinned as a ``pyproject.toml`` git dependency (interop-013)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gnn.importers import PinError, check_importer, read_dependency_pin

from .test_importers import VALID_SPEC as SPEC

COMMIT = "574a43ed25670d52e1e6c0a8418ab25cb2f47041"
OTHER = "8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1"
URL = "https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git"


def _project(root: Path, body: str, *, spec: bool = True) -> Path:
    path = root / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    if spec:
        model = root / "models" / "m.gnn.md"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_text(SPEC, encoding="utf-8")
    return path


UV_SOURCE = f"""\
[project]
name = "consumer"
version = "0"
dependencies = ["generalized-notation-notation"]

[tool.uv.sources]
generalized-notation-notation = {{ git = "{URL}", rev = "{COMMIT}" }}
"""


def test_uv_source_table_is_a_dependency_pin(tmp_path: Path) -> None:
    pin = read_dependency_pin(_project(tmp_path, UV_SOURCE))
    assert pin is not None
    assert pin.kind == "dependency"
    assert pin.commit == COMMIT
    assert pin.tag is None
    assert pin.repository == "ActiveInferenceInstitute/Generalized_Notation_Notation"


@pytest.mark.parametrize(
    "requirement",
    [
        f"generalized-notation-notation @ git+{URL}@{COMMIT}",
        f"generalized-notation-notation[dev] @ git+{URL}@{COMMIT} ; python_version >= '3.12'",
        f"gnn @ git+ssh://git@github.com/ActiveInferenceInstitute/Generalized_Notation_Notation@{COMMIT}",
    ],
)
def test_pep508_direct_reference_is_a_dependency_pin(
    tmp_path: Path, requirement: str
) -> None:
    body = f'[project]\nname = "c"\nversion = "0"\ndependencies = [{json.dumps(requirement)}]\n'
    pin = read_dependency_pin(_project(tmp_path, body))
    assert pin is not None and pin.commit == COMMIT


def test_poetry_git_table_is_a_dependency_pin(tmp_path: Path) -> None:
    body = (
        "[tool.poetry.group.dev.dependencies]\n"
        f'gnn = {{ git = "{URL}", rev = "{COMMIT}" }}\n'
    )
    pin = read_dependency_pin(_project(tmp_path, body))
    assert pin is not None and pin.commit == COMMIT


def test_unrelated_git_sources_are_not_pins(tmp_path: Path) -> None:
    body = (
        "[tool.uv.sources]\n"
        f'other = {{ git = "https://github.com/someone/else.git", rev = "{COMMIT}" }}\n'
        "[project]\nname = 'c'\nversion = '0'\n"
        f'dependencies = ["x @ git+https://github.com/a/b@{COMMIT}", "numpy>=2"]\n'
    )
    assert read_dependency_pin(_project(tmp_path, body)) is None


@pytest.mark.parametrize(
    "table",
    [
        f'{{ git = "{URL}", branch = "main" }}',
        f'{{ git = "{URL}", tag = "v6.0.0" }}',
        f'{{ git = "{URL}" }}',
    ],
)
def test_branch_or_tag_only_source_is_an_error(tmp_path: Path, table: str) -> None:
    _project(tmp_path, f"[tool.uv.sources]\ngnn = {table}\n")
    with pytest.raises(PinError, match="without a commit rev"):
        read_dependency_pin(tmp_path / "pyproject.toml")
    report = check_importer(tmp_path)
    assert not report["ok"]
    assert [f["code"] for f in report["findings"] if f["level"] == "error"] == [
        "pin-unreadable"
    ]


def test_short_rev_fails_the_commit_shape_check(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE.replace(COMMIT, "574a43ed"))
    report = check_importer(tmp_path)
    assert "pin-commit-shape" in {f["code"] for f in report["findings"]}
    assert not report["ok"]


def test_disagreeing_dependency_sources_are_an_error(tmp_path: Path) -> None:
    body = UV_SOURCE.replace(
        'dependencies = ["generalized-notation-notation"]',
        f'dependencies = ["generalized-notation-notation @ git+{URL}@{OTHER}"]',
    )
    with pytest.raises(PinError, match="disagree"):
        read_dependency_pin(_project(tmp_path, body))


def test_check_passes_with_expected_tag_bound_by_commit(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE)
    report = check_importer(
        tmp_path, expected_tag="v6.0.0", expected_commit=COMMIT, typecheck_specs=False
    )
    assert report["ok"], report["findings"]
    assert report["pin"]["kind"] == "dependency"
    assert report["pin"]["path"] == "pyproject.toml"
    codes = {f["code"] for f in report["findings"]}
    assert "pin-schema-unversioned" not in codes
    assert report["specs"]["count"] == 1


def test_expected_tag_without_commit_cannot_be_resolved(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE)
    report = check_importer(tmp_path, expected_tag="v6.0.0")
    assert "pin-tag-mismatch" in {f["code"] for f in report["findings"]}


def test_wrong_commit_is_a_mismatch(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE)
    report = check_importer(tmp_path, expected_tag="v6.0.0", expected_commit=OTHER)
    codes = {f["code"] for f in report["findings"]}
    assert "pin-commit-mismatch" in codes
    assert "pin-tag-mismatch" in codes


def _pin_file(root: Path, commit: str) -> None:
    path = root / ".github" / "gnn-pin.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "gnn-importer-pin/v1",
                "repository": "ActiveInferenceInstitute/Generalized_Notation_Notation",
                "tag": "v6.0.0",
                "commit": commit,
                "recorded": "2026-12-08",
            }
        ),
        encoding="utf-8",
    )


def test_pin_file_wins_and_agreeing_dependency_is_silent(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE)
    _pin_file(tmp_path, COMMIT)
    report = check_importer(tmp_path)
    assert report["ok"], report["findings"]
    assert report["pin"]["kind"] == "file"
    assert report["pin"]["path"] == ".github/gnn-pin.json"


def test_pin_file_and_dependency_that_disagree_conflict(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE)
    _pin_file(tmp_path, OTHER)
    report = check_importer(tmp_path)
    assert not report["ok"]
    assert "pin-conflict" in {f["code"] for f in report["findings"]}


def test_unreadable_dependency_beside_a_pin_file_is_a_warning(tmp_path: Path) -> None:
    _project(
        tmp_path, f'[tool.uv.sources]\ngnn = {{ git = "{URL}", branch = "main" }}\n'
    )
    _pin_file(tmp_path, COMMIT)
    report = check_importer(tmp_path)
    assert report["ok"], report["findings"]
    assert "pin-dependency-unreadable" in {f["code"] for f in report["findings"]}


def test_no_pin_file_and_no_gnn_dependency_is_still_pin_missing(tmp_path: Path) -> None:
    _project(
        tmp_path, '[project]\nname = "c"\nversion = "0"\ndependencies = ["numpy"]\n'
    )
    report = check_importer(tmp_path)
    missing = [f for f in report["findings"] if f["code"] == "pin-missing"]
    assert missing and "pyproject.toml" in missing[0]["message"]


def test_explicit_pin_path_ignores_the_dependency(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE)
    _pin_file(tmp_path, OTHER)
    report = check_importer(tmp_path, pin_path=Path(".github/gnn-pin.json"))
    assert "pin-conflict" not in {f["code"] for f in report["findings"]}


def test_tool_gnn_spec_files_are_authoritative(tmp_path: Path) -> None:
    body = UV_SOURCE + '\n[tool.gnn]\nspec_files = ["course/model.md"]\n'
    _project(tmp_path, body)  # also writes models/m.gnn.md, which must be ignored
    model = tmp_path / "course" / "model.md"
    model.parent.mkdir()
    model.write_text(SPEC, encoding="utf-8")
    report = check_importer(tmp_path, expected_commit=COMMIT)
    assert report["ok"], report["findings"]
    assert report["specs"]["files"] == ["course/model.md"]
    assert report["pin"]["spec_files"] == ["course/model.md"]


def test_tool_gnn_empty_spec_files_disables_discovery(tmp_path: Path) -> None:
    _project(tmp_path, UV_SOURCE + "\n[tool.gnn]\nspec_files = []\n")
    report = check_importer(tmp_path)
    assert report["specs"]["count"] == 0


@pytest.mark.parametrize(
    "declared", ['["../outside.md"]', '["/abs.md"]', "3", '["a.md", "a.md"]']
)
def test_tool_gnn_spec_files_unsafe_or_malformed(tmp_path: Path, declared: str) -> None:
    _project(tmp_path, UV_SOURCE + f"\n[tool.gnn]\nspec_files = {declared}\n")
    with pytest.raises(PinError):
        read_dependency_pin(tmp_path / "pyproject.toml")
