"""core-021: retired brace-syntax rules and the deprecated validation helpers.

A module-level DeprecationWarning fires once per process, so each import is
checked in a fresh interpreter with ``-W error::DeprecationWarning``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from gnn.validation.semantic_validator import SemanticValidator

SRC = Path(__file__).resolve().parents[2] / "src"

DEPRECATED = [
    "gnn.validation.simple",
    "gnn.type_checker.analysis_utils",
    "gnn.type_checker.estimation_strategies",
]


def _import_in_fresh_process(statement: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(SRC), env.get("PYTHONPATH", "")) if part
    )
    return subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", statement],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("module_name", DEPRECATED)
def test_deprecated_module_warns_on_import(module_name: str) -> None:
    result = _import_in_fresh_process(f"import {module_name}")
    assert result.returncode != 0
    assert (
        f"DeprecationWarning: {module_name} is scheduled for removal" in result.stderr
    )


def test_validation_package_import_does_not_warn() -> None:
    result = _import_in_fresh_process(
        "import gnn.validation, gnn.type_checker, gnn.type_checker.resource_estimator"
    )
    assert result.returncode == 0, result.stderr


def test_simple_validator_attribute_still_resolves_with_warning() -> None:
    result = _import_in_fresh_process("from gnn.validation import SimpleValidator")
    assert "gnn.validation.simple is scheduled for removal" in result.stderr
    ok = _import_in_fresh_process(
        "import warnings; warnings.simplefilter('ignore', DeprecationWarning); "
        "from gnn.validation import SimpleValidator; "
        "import gnn.validation.simple as s; assert SimpleValidator is s.SimpleValidator"
    )
    assert ok.returncode == 0, ok.stderr


@pytest.mark.parametrize("level", ["basic", "standard", "strict", "research"])
def test_brace_syntax_rules_are_retired(level: str) -> None:
    legacy = (
        "ModelName: legacy\n"
        "StateSpaceBlock {\n  Name: s\n  Dimensions: 0\n}\n"
        "Connection {\n  From: s\n  To: missing\n}\n"
        "Connection {\n  From: missing\n  To: s\n}\n"
    )
    result = SemanticValidator(level).validate(legacy)
    messages = [*result["errors"], *result["warnings"]]
    for retired in (
        "StateSpaceBlock at index",
        "Empty StateSpaceBlock",
        "Connection at index",
        "references non-existent",
        "Isolated blocks",
        "circular dependencies detected in blocks",
        "mismatched dimensions",
    ):
        assert not any(retired in str(message) for message in messages), (
            retired,
            messages,
        )


def test_simple_validator_skips_pickles(tmp_path: Path) -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from gnn.validation.simple import SimpleValidator

    (tmp_path / "model.pkl").write_bytes(b"\x80\x04\x95binary")
    assert ".pkl" not in SimpleValidator().valid_extensions
    result = SimpleValidator().validate_directory(tmp_path)
    assert not any("From field" in str(error) for error in result.get("errors", [])), (
        result
    )
