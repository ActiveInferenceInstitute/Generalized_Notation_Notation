"""Controls for exact-source, provider-independent release qualification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# run.sh refuses any other uv, so the stand-in reports the version it asks for.
_PIN = re.search(r'UV_GATE_VERSION="([^"]+)"', (ROOT / "run.sh").read_text("utf-8"))
assert _PIN is not None
UV_GATE_VERSION = _PIN.group(1)
COMMAND = ROOT / "scripts" / "qualify_release.py"


def git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True
    ).strip()


@pytest.fixture
def candidate(tmp_path):
    checkout = tmp_path / "source"
    checkout.mkdir()
    git(checkout, "init", "-q")
    git(checkout, "config", "user.name", "Tests")
    git(checkout, "config", "user.email", "test@example.invalid")
    (checkout / "pyproject.toml").write_text('[project]\nversion = "5.2.1"\n')
    (checkout / "uv.lock").write_text("version = 1\n")
    (checkout / ".github").mkdir()
    (checkout / ".github/build-requirements.txt").write_text("pinned requirements\n")
    (checkout / ".github/fep-lean-pair.json").write_text(
        json.dumps(
            {
                "repository": "ActiveInferenceInstitute/fep_formal",
                "revision": "a" * 40,
            }
        )
    )
    shutil.copy(ROOT / "run.sh", checkout / "run.sh")
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "Exact test candidate")
    return (
        checkout,
        git(checkout, "rev-parse", "HEAD"),
        git(checkout, "rev-parse", "HEAD^{tree}"),
    )


@pytest.fixture
def simulated_gate(tmp_path, monkeypatch):
    executable = tmp_path / "uv"
    executable.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$SIMULATED_GATE_LOG"\n'
        'case "$*" in\n'
        f"  --version) printf 'uv {UV_GATE_VERSION}\\n';;\n"
        '  *" platform,sys;"*) printf "CPython 3.14.10\\n%s\\n" "$TEST_PYTHON";;\n'
        "  *check_repo_terminology.py*)\n"
        '    if [ -n "${SIMULATED_SOURCE_DRIFT:-}" ]; then printf "changed\\n" >> uv.lock; fi\n'
        '    exit "${SIMULATED_TERMINOLOGY_RESULT:-0}";;\n'
        "esac\n"
    )
    executable.chmod(0o700)
    log = tmp_path / "observed-commands.log"
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SIMULATED_GATE_LOG", str(log))
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    return log


def qualification(operation, identity, evidence, *arguments):
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(COMMAND),
            operation,
            *map(str, identity),
            "--evidence-dir",
            str(evidence),
            *map(str, arguments),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def collect(identity, evidence, output, *arguments):
    return qualification("collect", identity, evidence, "--output", output, *arguments)


def test_source_bookends_and_locked_gate_order(candidate, simulated_gate, tmp_path):
    evidence = tmp_path / "evidence"
    run = qualification("run", candidate, evidence, "--stage", "repository_gates")
    assert run.returncode == 0, run.stderr
    commands = simulated_gate.read_text()
    assert commands.index("check_repo_terminology.py") < commands.index("--cov=gnn")
    assert (
        "not pipeline and not mcp and not ollama and not env_heavy and not toolchain"
        in commands
    )
    receipt = json.loads((evidence / "repository_gates/receipt.json").read_bytes())
    assert receipt["before"] == receipt["after"]
    assert receipt["runtime_before"] == receipt["runtime_after"]
    checked = qualification(
        "run", candidate, evidence, "--stage", "repository_gates", "--resume"
    )
    assert checked.returncode == 0, checked.stderr

    checkout, revision, _tree = candidate
    git(checkout, "commit", "--allow-empty", "-qm", "Accepted same-tree revision")
    accepted = git(checkout, "rev-parse", "HEAD")
    summary = tmp_path / "summary.json"
    result = collect(
        candidate,
        evidence,
        summary,
        "--accepted-revision",
        accepted,
        "--require",
        "repository_gates",
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(summary.read_bytes())
    assert record["status"] == "passed"
    assert (
        record["qualified_revision"] == revision
        and record["release_revision"] == accepted
    )


def test_terminology_failure_stops_before_coverage(
    candidate, simulated_gate, tmp_path, monkeypatch
):
    monkeypatch.setenv("SIMULATED_TERMINOLOGY_RESULT", "1")
    evidence = tmp_path / "evidence"
    result = qualification("run", candidate, evidence, "--stage", "repository_gates")
    assert result.returncode == 1
    assert "--cov=gnn" not in simulated_gate.read_text()
    receipt = json.loads((evidence / "repository_gates/receipt.json").read_bytes())
    assert receipt["status"] == "failed" and receipt["exit_code"] == 1


def test_post_execution_bookend_rejects_source_changes(
    candidate, simulated_gate, tmp_path, monkeypatch
):
    monkeypatch.setenv("SIMULATED_SOURCE_DRIFT", "1")
    evidence = tmp_path / "evidence"
    result = qualification("run", candidate, evidence, "--stage", "release_preflight")
    assert result.returncode == 1 and "checkout must be clean" in result.stderr
    assert (evidence / "release_preflight/run.log").is_file()
    assert not (evidence / "release_preflight/receipt.json").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("unknown", "revision differs"),
        ("tree", "tree differs"),
        ("dirty", "must be clean"),
        ("hidden", "hidden or unavailable"),
    ],
)
def test_reject_missing_or_inexact_source(candidate, tmp_path, change, message):
    checkout, revision, tree = candidate
    if change == "unknown":
        revision = "0" * 40
    elif change == "tree":
        tree = "0" * 40
    elif change == "dirty":
        (checkout / "uv.lock").write_text("changed")
    else:
        git(checkout, "update-index", "--assume-unchanged", "uv.lock")
    evidence = tmp_path / "evidence"
    result = qualification(
        "run", (checkout, revision, tree), evidence, "--stage", "repository_gates"
    )
    assert result.returncode == 1 and message in result.stderr
    assert not evidence.exists()


def test_reject_missing_stale_or_mutated_direct_evidence(
    candidate, simulated_gate, tmp_path
):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    summary = tmp_path / "summary.json"
    missing = collect(candidate, evidence, summary, "--require", "release_preflight")
    assert missing.returncode == 1 and "missing" in missing.stderr
    run = qualification("run", candidate, evidence, "--stage", "release_preflight")
    assert run.returncode == 0, run.stderr
    (evidence / "release_preflight/run.log").write_text("modified\n")
    modified = collect(candidate, evidence, summary, "--require", "release_preflight")
    assert modified.returncode == 1 and "stale retained log" in modified.stderr
    assert not summary.exists()


def test_reject_stale_companion_and_check_its_reviewed_digest(candidate, tmp_path):
    _checkout, revision, tree = candidate
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    pair = tmp_path / "pair.json"
    pair.write_text(
        json.dumps(
            {
                "status": "passed",
                "gnn_revision": revision,
                "gnn_tree": tree,
                "fep_revision": "b" * 40,
            }
        )
    )
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "fep_pair": {
                    "path": pair.name,
                    "sha256": hashlib.sha256(pair.read_bytes()).hexdigest(),
                },
            }
        )
    )
    summary = tmp_path / "summary.json"
    result = collect(
        candidate, evidence, summary, "--require", "fep_pair", "--retained-plan", plan
    )
    assert result.returncode == 1 and "stale FEP companion receipt" in result.stderr
    pair.write_text("{}")
    result = collect(
        candidate, evidence, summary, "--require", "fep_pair", "--retained-plan", plan
    )
    assert result.returncode == 1 and "stale reviewed receipt" in result.stderr
    assert not summary.exists()


def test_reject_mutated_artifact_in_retained_scope(candidate, tmp_path):
    _checkout, revision, tree = candidate
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    artifact = tmp_path / "native.log"
    artifact.write_text("native result\n")
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(
            {
                "status": "passed",
                "qualified_revision": revision,
                "source_tree": tree,
                "scope": "one native fixture",
                "artifacts": {
                    artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()
                },
            }
        )
    )
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "native_backends": {
                    "path": native.name,
                    "sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                },
            }
        )
    )
    qualified = tmp_path / "before.json"
    result = collect(
        candidate,
        evidence,
        qualified,
        "--require",
        "native_backends",
        "--retained-plan",
        plan,
    )
    assert result.returncode == 0, result.stderr
    artifact.write_text("modified\n")
    result = collect(
        candidate,
        evidence,
        tmp_path / "after.json",
        "--require",
        "native_backends",
        "--retained-plan",
        plan,
    )
    assert result.returncode == 1 and "stale retained artifact" in result.stderr
