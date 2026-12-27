"""Coverage tests for the maintained pipeline hardening review artifact."""

from __future__ import annotations

import re
import shlex
from argparse import ArgumentError, ArgumentParser
from pathlib import Path

from gnn.pipeline.step_registry import discover_steps

REPO_ROOT = Path(__file__).resolve().parents[2]
REVIEW_PATH = REPO_ROOT / "docs" / "pipeline" / "pipeline_stage_hardening_review.md"
GRIDWORLD_GUIDES = (
    REVIEW_PATH,
    REPO_ROOT / "docs" / "pipeline" / "validation_evidence_guide.md",
    REPO_ROOT / "input" / "gnn_files" / "pomdp_gridworld" / "README.md",
)


def test_pipeline_stage_hardening_review_covers_all_steps() -> None:
    text = REVIEW_PATH.read_text(encoding="utf-8")

    assert "Pipeline Stage Hardening Review" in text
    assert "Last reviewed" in text

    documented_steps = {
        int(match.group(1))
        for match in re.finditer(r"^\|\s*(\d+)\s*\|", text, flags=re.MULTILINE)
    }
    assert documented_steps == set(range(25))


def _gridworld_command_args(text: str, guide: Path) -> list[str]:
    blocks = re.finditer(
        r"<!--.*?(?:-->|\Z)|^(?P<fence>(?P<marker>[`~])(?P=marker){2,})(?!(?P=marker))"
        r"(?P<language>[^\n]*)\n(?P<body>.*?)(?:^(?P=fence)(?P=marker)*[ \t]*$|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    commands = [
        block["body"].strip()
        for block in blocks
        if (block["language"] or "").strip() in {"bash", "sh"}
        and "src/gnn/main.py" in block["body"]
        and "--only-steps" in block["body"]
    ]
    assert len(commands) == 1, (
        f"{guide}: expected one fenced GridWorld --only-steps example, found {len(commands)}"
    )

    # One literal command, with continuations allowed only between whole words.
    literal = r"[\w./,=#+-]"
    word = rf"""(?!#)(?:{literal}|"{literal}*"|'{literal}*')+"""
    gap = r"(?:[ \t]+(?:\\\n[ \t]*)?|\\\n[ \t]+)"
    command = commands[0]
    assert re.fullmatch(rf"{word}(?:{gap}{word})*", command), (
        f"{guide}: expected one literal GridWorld command without shell operators or comments"
    )
    args = shlex.split(command.replace("\\\n", ""), comments=False)
    for prefix in (
        ["uv", "run", "python", "src/gnn/main.py"],
        ["uv", "run", "--extra", "dev", "python", "src/gnn/main.py"],
    ):
        if args[: len(prefix)] == prefix:
            return args[len(prefix) :]
    raise AssertionError(f"{guide}: unexpected GridWorld command prefix: {args!r}")


def _step_ids(value: str, guide: Path, option: str) -> list[int]:
    try:
        return [int(step) for step in value.split(",")]
    except ValueError as error:
        raise AssertionError(
            f"{guide}: invalid step IDs for {option}: {value!r}"
        ) from error


def test_pipeline_stage_hardening_review_locks_gridworld_contract() -> None:
    parser = ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for option in ("--target-dir", "--frameworks", "--only-steps", "--skip-steps"):
        parser.add_argument(option, action="append")
    parser.add_argument("--verbose", action="store_true")

    registry = discover_steps()
    required_steps = {3, 5, 8, 11, 12, 16}
    for path in GRIDWORLD_GUIDES:
        guide = path.relative_to(REPO_ROOT)
        args = _gridworld_command_args(path.read_text(encoding="utf-8"), guide)
        try:
            options, extra_args = parser.parse_known_args(args)
        except ArgumentError as error:
            raise AssertionError(
                f"{guide}: invalid GridWorld command: {error}"
            ) from error
        assert not extra_args, (
            f"{guide}: unexpected GridWorld arguments: {extra_args!r}"
        )

        assert options.target_dir == ["input/gnn_files/pomdp_gridworld"], (
            f"{guide}: unexpected GridWorld --target-dir: {options.target_dir!r}"
        )
        assert options.frameworks == ["pymdp,rxinfer,activeinference_jl"], (
            f"{guide}: unexpected GridWorld --frameworks: {options.frameworks!r}"
        )
        assert options.verbose, f"{guide}: GridWorld command requires --verbose"
        assert options.only_steps and len(options.only_steps) == 1, (
            f"{guide}: expected one --only-steps selection"
        )
        assert not options.skip_steps or len(options.skip_steps) == 1, (
            f"{guide}: expected at most one --skip-steps selection"
        )

        selected = _step_ids(options.only_steps[0], guide, "--only-steps")
        skipped = (
            set(_step_ids(options.skip_steps[0], guide, "--skip-steps"))
            if options.skip_steps
            else set()
        )
        selection = set(selected)
        assert len(selection) == len(selected), (
            f"{guide}: duplicate steps in {selected}"
        )
        unknown = (selection | skipped) - registry.keys()
        assert not unknown, f"{guide}: unknown step IDs {sorted(unknown)}"
        canceled = selection & skipped
        assert not canceled, (
            f"{guide}: --skip-steps cancels selected steps {sorted(canceled)}"
        )
        missing = required_steps - selection
        assert not missing, (
            f"{guide}: missing required GridWorld steps {sorted(missing)}"
        )

        completed: set[int] = set()
        for step in selected:
            missing = set(registry[step].prerequisites) - completed
            assert not missing, (
                f"{guide}: Step {step} needs earlier steps {sorted(missing)}"
            )
            completed.add(step)

    text = REVIEW_PATH.read_text(encoding="utf-8")
    for schema in (
        "pymdp_simulation_v1",
        "rxinfer_simulation_v1",
        "activeinference_jl_simulation_v1",
        "gridworld_analysis_manifest_v1",
    ):
        assert schema in text

    for artifact in (
        "simulation_results.json",
        "gridworld_analysis_manifest.json",
        "PNG",
        "GIF",
    ):
        assert artifact in text


def test_pipeline_stage_hardening_review_lists_required_gates() -> None:
    text = REVIEW_PATH.read_text(encoding="utf-8")

    required_commands = (
        "uv run --extra dev ruff format --check src scripts",
        "uv run --extra dev ruff check src scripts",
        "uv run --extra dev mypy src --show-error-codes",
        "uv run --extra dev bandit -r src -c pyproject.toml -q",
        "uv run --extra dev python scripts/check_repo_terminology.py --strict",
        "uv run --extra dev python scripts/check_maintained_doc_terms.py --strict",
        "uv run --extra dev python docs/development/docs_audit.py --strict --check-anchors --no-write",
        "uv run --extra dev python scripts/check_gnn_doc_patterns.py --strict",
        "uv run --extra dev python -m pytest tests/pipeline/test_pomdp_gridworld_cross_framework.py -q --tb=short",
        "uv run --extra dev python -m pytest --collect-only tests/ -q --tb=no",
        "uv run --extra dev python -m pytest tests/ -q --tb=no",
    )
    for command in required_commands:
        assert command in text
