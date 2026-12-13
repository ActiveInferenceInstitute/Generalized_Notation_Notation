"""Tests for scripts/check_pair_pin_freshness.py, the pair-pin freshness gate.

pair-pin-freshness.yml runs this gate. The fixtures use a throwaway companion
Git repository and check the documented exit contract:
- 0 when the pin is an ancestor of the companion HEAD and every bound FEP owner
  digest matches;
- 2 for a pin off the companion history, an unknown pin, a malformed pair file,
  owner-content drift or a malformed source pin;
- 1 when the companion checkout is unusable.
The receipt is written for every outcome.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers import load_module_from_path

REPO_ROOT = Path(__file__).resolve().parents[2]
FEP = "ActiveInferenceInstitute/fep_formal"
GIT_ENV = {
    "GIT_AUTHOR_NAME": "gnn-test",
    "GIT_AUTHOR_EMAIL": "gnn-test@example.invalid",
    "GIT_COMMITTER_NAME": "gnn-test",
    "GIT_COMMITTER_EMAIL": "gnn-test@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _load_gate() -> ModuleType:
    return load_module_from_path(
        "check_pair_pin_freshness",
        REPO_ROOT / "scripts" / "check_pair_pin_freshness.py",
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **GIT_ENV},
    ).stdout.strip()


@pytest.fixture
def companion(tmp_path: Path) -> dict[str, object]:
    """Companion repo: base -> tip on the default branch, plus a side commit."""
    repo = tmp_path / "companion"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    commits = {}
    for name in ("base", "tip"):
        (repo / f"{name}.txt").write_text(name, encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", name)
        commits[name] = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "side", commits["base"])
    (repo / "side.txt").write_text("side", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "side")
    commits["side"] = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    return {"dir": repo, **commits}


def _pair(tmp_path: Path, revision: str, repository: str = FEP, **extra: str) -> Path:
    path = tmp_path / "pair.json"
    path.write_text(
        json.dumps({"repository": repository, "revision": revision, **extra}),
        encoding="utf-8",
    )
    return path


def _gnn_tree(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "gnn"
    (root / "src").mkdir(parents=True)
    owners = {"pyproject.toml": b"[project]\n", "src/main.py": b"print(1)\n"}
    for name, data in owners.items():
        (root / name).write_bytes(data)
    return root, {
        name: hashlib.sha256(data).hexdigest() for name, data in owners.items()
    }


def _source_pin(tmp_path: Path, owners: object, schema_version: int = 1) -> Path:
    path = tmp_path / "source-pin.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "gnn": {"owners": owners},
                "fep_lean": {"owners": {"tip.txt": hashlib.sha256(b"tip").hexdigest()}},
            }
        ),
        encoding="utf-8",
    )
    return path


def _main(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["check_pair_pin_freshness.py", *args])
    return int(_load_gate().main())


def _receipt(directory: Path) -> dict:
    return json.loads((directory / "pair-pin-freshness.json").read_text())


def test_ancestor_pin_is_fresh_and_reports_lag(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _pair(
        tmp_path, companion["base"], repository="ActiveInferenceInstitute/GEO_INFER"
    )
    receipts = tmp_path / "receipts"
    code = _main(
        monkeypatch,
        "--check",
        str(pair),
        str(companion["dir"]),
        "--receipts-dir",
        str(receipts),
    )
    assert code == 0
    receipt = _receipt(receipts)
    assert receipt["result"] == "fresh"
    assert receipt["checks"][0]["behind"] == 1
    assert receipt["checks"][0]["companion_head"] == companion["tip"]


def test_pin_off_the_default_branch_is_stale(
    tmp_path: Path,
    companion: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pair = _pair(tmp_path, companion["side"])
    receipts = tmp_path / "receipts"
    code = _main(
        monkeypatch,
        "--check",
        str(pair),
        str(companion["dir"]),
        "--receipts-dir",
        str(receipts),
    )
    assert code == 2
    assert "RE-PIN REQUIRED" in capsys.readouterr().err
    assert _receipt(receipts)["checks"][0]["status"] == "stale"


def test_unknown_pin_is_stale_not_fresh(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _pair(tmp_path, "1" * 40)
    assert _main(monkeypatch, "--check", str(pair), str(companion["dir"])) == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"repository": FEP},
        {"repository": FEP, "revision": "abc123"},
        {"repository": FEP, "revision": None},
        {"repository": 12, "revision": "0" * 40},
        {"repository": "not a slug", "revision": "0" * 40},
        {"repository": FEP, "revision": "0" * 40, "extra": "key"},
    ],
)
def test_malformed_pair_file_is_a_usage_failure(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch, payload: dict
) -> None:
    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps(payload), encoding="utf-8")
    receipts = tmp_path / "receipts"
    code = _main(
        monkeypatch,
        "--check",
        str(pair),
        str(companion["dir"]),
        "--receipts-dir",
        str(receipts),
    )
    assert code == 2
    assert _receipt(receipts)["checks"][0]["status"] == "usage"


def test_unusable_companion_is_operational(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    not_git = tmp_path / "not-a-checkout"
    not_git.mkdir()
    receipts = tmp_path / "receipts"
    code = _main(
        monkeypatch,
        "--check",
        str(_pair(tmp_path, "0" * 40)),
        str(not_git),
        "--receipts-dir",
        str(receipts),
    )
    assert code == 1
    assert _receipt(receipts)["result"] == "operational"


def test_matching_fep_owner_content_is_fresh(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, digests = _gnn_tree(tmp_path)
    receipts = tmp_path / "receipts"
    code = _main(
        monkeypatch,
        "--check",
        str(_pair(tmp_path, companion["tip"])),
        str(companion["dir"]),
        "--source-pin",
        str(_source_pin(tmp_path, digests)),
        "--gnn-root",
        str(root),
        "--receipts-dir",
        str(receipts),
    )
    assert code == 0
    check = _receipt(receipts)["checks"][0]
    companion_content = check["fep_content"]
    assert companion_content["matched"] == companion_content["checked"] == 1
    assert companion_content["mismatches"] == []
    content = check["content"]
    assert (content["checked"], content["matched"], content["mismatches"]) == (2, 2, [])


def test_fep_owner_drift_is_stale_even_when_pin_is_fresh(
    tmp_path: Path,
    companion: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, digests = _gnn_tree(tmp_path)
    (root / "src" / "main.py").write_bytes(b"print(2)\n")
    code = _main(
        monkeypatch,
        "--check",
        str(_pair(tmp_path, companion["tip"])),
        str(companion["dir"]),
        "--source-pin",
        str(_source_pin(tmp_path, digests)),
        "--gnn-root",
        str(root),
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "owner drift: src/main.py" in captured.out
    assert "RE-FREEZE REQUIRED" in captured.err


def test_missing_fep_owner_file_counts_as_drift(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, digests = _gnn_tree(tmp_path)
    (root / "pyproject.toml").unlink()
    code = _main(
        monkeypatch,
        "--check",
        str(_pair(tmp_path, companion["tip"])),
        str(companion["dir"]),
        "--source-pin",
        str(_source_pin(tmp_path, digests)),
        "--gnn-root",
        str(root),
    )
    assert code == 2


@pytest.mark.parametrize(
    ("owners", "schema_version"),
    [
        ({}, 1),
        ({"pyproject.toml": "not-a-digest"}, 1),
        ({"pyproject.toml": "0" * 64}, 2),
    ],
    ids=["no-owners", "bad-digest", "bad-schema"],
)
def test_malformed_source_pin_is_a_usage_failure(
    tmp_path: Path,
    companion: dict,
    monkeypatch: pytest.MonkeyPatch,
    owners: object,
    schema_version: int,
) -> None:
    root, _ = _gnn_tree(tmp_path)
    code = _main(
        monkeypatch,
        "--check",
        str(_pair(tmp_path, companion["tip"])),
        str(companion["dir"]),
        "--source-pin",
        str(_source_pin(tmp_path, owners, schema_version)),
        "--gnn-root",
        str(root),
    )
    assert code == 2


def test_source_pin_ignored_for_non_fep_pairs(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _gnn_tree(tmp_path)
    pair = _pair(
        tmp_path, companion["tip"], repository="ActiveInferenceInstitute/GEO_INFER"
    )
    code = _main(
        monkeypatch,
        "--check",
        str(pair),
        str(companion["dir"]),
        "--source-pin",
        str(_source_pin(tmp_path, {})),
        "--gnn-root",
        str(root),
    )
    assert code == 0


def test_committed_pair_files_are_well_formed() -> None:
    gate = _load_gate()
    for name in ("fep-lean-pair.json", "gnn-pair.json"):
        pair = gate._load_pair(REPO_ROOT / ".github" / name)
        assert pair["repository"].startswith("ActiveInferenceInstitute/")


@pytest.mark.parametrize("gnn_drift", [False, True])
def test_companion_drift_is_stale_even_with_a_reachable_pin(
    tmp_path: Path,
    companion: dict,
    monkeypatch: pytest.MonkeyPatch,
    gnn_drift: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, digests = _gnn_tree(tmp_path)
    if gnn_drift:
        (root / "src/main.py").unlink()
    receipts = tmp_path / "receipts"
    (companion["dir"] / "tip.txt").write_bytes(b"changed")
    code = _main(
        monkeypatch,
        "--check",
        str(_pair(tmp_path, companion["base"])),
        str(companion["dir"]),
        "--source-pin",
        str(_source_pin(tmp_path, digests)),
        "--gnn-root",
        str(root),
        "--receipts-dir",
        str(receipts),
    )
    assert code == 2
    check = _receipt(receipts)["checks"][0]
    assert check["behind"] == 1
    assert check["status"] == "stale"
    assert check["content"]["matched"] == (1 if gnn_drift else 2)
    assert check["fep_content"]["mismatches"] == [
        {
            "owner": "tip.txt",
            "recorded": hashlib.sha256(b"tip").hexdigest(),
            "actual": hashlib.sha256(b"changed").hexdigest(),
        }
    ]
    captured = capsys.readouterr()
    assert "FEP owner drift: tip.txt" in captured.out
    assert ("GNN owner drift: src/main.py" in captured.out) == gnn_drift
    assert "RE-FREEZE REQUIRED" in captured.err


@pytest.mark.parametrize(
    "bad", ["absent", "empty", "bad_digest", "outside", "absolute", "symlink"]
)
def test_invalid_companion_binding_is_rejected(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    root, digests = _gnn_tree(tmp_path)
    pin = _source_pin(tmp_path, digests)
    doc = json.loads(pin.read_text(encoding="utf-8"))
    owners = doc["fep_lean"]["owners"]
    if bad == "absent":
        del doc["fep_lean"]
    elif bad == "empty":
        owners.clear()
    elif bad == "bad_digest":
        owners["tip.txt"] = "wrong"
    else:
        external = tmp_path / "external.txt"
        external.write_bytes(b"tip")
        if bad == "symlink":
            (companion["dir"] / "link").symlink_to(tmp_path, target_is_directory=True)
        name = {
            "absolute": str(external),
            "outside": "../external.txt",
            "symlink": "link/external.txt",
        }[bad]
        owners[name] = owners.pop("tip.txt")
    pin.write_text(json.dumps(doc), encoding="utf-8")
    receipts = tmp_path / "receipts"
    assert (
        _main(
            monkeypatch,
            "--check",
            str(_pair(tmp_path, companion["tip"])),
            str(companion["dir"]),
            "--source-pin",
            str(pin),
            "--gnn-root",
            str(root),
            "--receipts-dir",
            str(receipts),
        )
        == 2
    )
    check = _receipt(receipts)["checks"][0]
    assert check["status"] == "usage"
    assert "fep_lean" in check["note"]


def test_duplicate_owner_is_rejected(
    tmp_path: Path, companion: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, digests = _gnn_tree(tmp_path)
    pin = _source_pin(tmp_path, digests)
    text = pin.read_text(encoding="utf-8").replace(
        '"tip.txt":', '"tip.txt": "discarded", "tip.txt":'
    )
    pin.write_text(text, encoding="utf-8")
    receipts = tmp_path / "receipts"
    assert (
        _main(
            monkeypatch,
            "--check",
            str(_pair(tmp_path, companion["tip"])),
            str(companion["dir"]),
            "--source-pin",
            str(pin),
            "--gnn-root",
            str(root),
            "--receipts-dir",
            str(receipts),
        )
        == 2
    )
    check = _receipt(receipts)["checks"][0]
    assert check["status"] == "usage"
    assert "duplicate JSON key 'tip.txt'" in check["note"]
