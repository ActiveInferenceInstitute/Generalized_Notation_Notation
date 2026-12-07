"""Pre-commit must lint and format with the ruff locked in ``uv.lock``.

A remote ``ruff-pre-commit`` hook pins its own ruff release, which Dependabot
does not update; it had fallen behind the locked ruff, so a commit hook and
``./run.sh lint`` could format the same file differently. The ruff hooks are
local and run the project's ruff through ``uv run --frozen --no-sync``.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _hooks() -> list[tuple[str, dict]]:
    config = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    return [(repo["repo"], hook) for repo in config["repos"] for hook in repo["hooks"]]


def test_no_remote_ruff_hook_repository() -> None:
    remotes = [repo for repo, _ in _hooks() if "ruff-pre-commit" in repo]
    assert not remotes, "ruff hooks must use the locked ruff, not a pinned hook repo"


def test_ruff_hooks_run_the_locked_ruff() -> None:
    ruff_hooks = {
        hook["id"]: (repo, hook) for repo, hook in _hooks() if "ruff" in hook["id"]
    }
    assert set(ruff_hooks) == {"ruff", "ruff-format"}
    for repo, hook in ruff_hooks.values():
        assert repo == "local"
        assert hook["language"] == "system"
        assert hook["entry"].startswith("uv run --frozen --no-sync ruff ")
