"""``uv.toml`` must mirror the ``[tool.uv]`` settings it shadows.

``pyproject.toml`` is a protected contract file, so ``uv.toml`` carries every
configurable uv setting (AGENTS.md, Runtime defaults). When the same key is set
in both files uv reads ``uv.toml`` and silently ignores ``[tool.uv]``, so a
security floor raised only in ``pyproject.toml`` would change nothing. These
checks make such a one-sided edit fail instead, and tie the floors to the
constraints recorded in ``uv.lock``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return tomllib.loads((REPO_ROOT / name).read_text(encoding="utf-8"))


def _normalise(value: object) -> object:
    # Lists of requirement strings are order-insensitive for uv.
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return sorted(value)
    return value


def test_shadowed_tool_uv_keys_match_uv_toml() -> None:
    uv_toml = _load("uv.toml")
    tool_uv = _load("pyproject.toml")["tool"]["uv"]
    shared = sorted(set(uv_toml) & set(tool_uv))
    mismatched = {
        key: {"uv.toml": uv_toml[key], "pyproject.toml": tool_uv[key]}
        for key in shared
        if _normalise(uv_toml[key]) != _normalise(tool_uv[key])
    }
    assert not mismatched, (
        "uv reads these keys from uv.toml and ignores [tool.uv]; "
        f"update both files together: {mismatched}"
    )


def test_lock_records_the_declared_constraint_floors() -> None:
    declared = sorted(
        req.replace(" ", "") for req in _load("uv.toml")["constraint-dependencies"]
    )
    locked = sorted(
        f"{entry['name']}{entry['specifier']}".replace(" ", "")
        for entry in _load("uv.lock")["manifest"]["constraints"]
    )
    assert declared == locked, "re-run `uv lock` after changing constraint floors"
