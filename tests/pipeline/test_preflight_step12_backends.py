"""Preflight's Step 12 required/optional backend split follows pyproject (core-022)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from gnn.pipeline import preflight

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _requirement_names(requirements: list[str]) -> set[str]:
    names = set()
    for requirement in requirements:
        match = re.match(r"[A-Za-z0-9_.\-]+", requirement)
        assert match is not None, requirement
        names.add(match.group(0).lower().replace("_", "-"))
    return names


@pytest.fixture(scope="module")
def project() -> dict[str, Any]:
    with PYPROJECT.open("rb") as handle:
        return dict(tomllib.load(handle)["project"])


def test_required_backends_are_core_dependencies(project: dict[str, Any]) -> None:
    core = _requirement_names(project["dependencies"])
    for _module, package in preflight.STEP12_REQUIRED_BACKENDS:
        assert package in core, f"{package} is not in [project].dependencies"


def test_optional_backends_live_only_in_their_extra(project: dict[str, Any]) -> None:
    core = _requirement_names(project["dependencies"])
    extras = project["optional-dependencies"]
    for _module, package, extra in preflight.STEP12_OPTIONAL_BACKENDS:
        assert package not in core
        assert package in _requirement_names(extras[extra])


def test_missing_torch_is_info_with_extra_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    real = preflight._import_dependency

    def fake(name: str) -> Any:
        if name == "torch":
            return None, "missing"
        return real(name)

    monkeypatch.setattr(preflight, "_import_dependency", fake)
    report = preflight.check_environment()
    torch_issues = [i for i in report.issues if "torch" in i.message]
    assert torch_issues, report.issues
    for issue in torch_issues:
        assert issue.severity == "info"
        assert issue.fix == "uv sync --extra torch"
