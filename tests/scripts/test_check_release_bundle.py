"""Tests for scripts/check_release_bundle.py, the release-bundle verifier.

Step 4 of the release procedure (docs/releases/README.md) runs this checker
before a version tag is created. These offline fixtures use a throwaway Git
repository and cover the checks that come before any receipt or artifact
content is read: the revision must be a full commit, the checkout must be clean
and at that commit, the package version must be stable, and the bundle must
hold the six core files plus any qualified archive set and optional SHA256SUMS.
They also check that ``main`` turns every rejection into exit status 1 with a
message. The full positive path was checked by hand against the published
v6.0.0 bundle at tag v6.0.0.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers import load_module_from_path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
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
        "check_release_bundle",
        SCRIPTS / "check_release_bundle.py",
        sys_path=SCRIPTS,
    )


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, **GIT_ENV}
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _checkout(tmp_path: Path, version: str = "6.0.0") -> tuple[Path, str]:
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "generalized-notation-notation"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-q", "-m", "release")
    return repo, _git(repo, "rev-parse", "HEAD")


def _bundle(tmp_path: Path, names: list[str]) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in names:
        (bundle / name).write_bytes(b"placeholder")
    return bundle


ASSETS = [
    "generalized_notation_notation-6.0.0-py3-none-any.whl",
    "generalized_notation_notation-6.0.0.tar.gz",
    "GNN-v6.0.0-manuscript.pdf",
    "v6.0.0-source-manifest.json",
    "gnn_bootstrap.py",
    "release-qualification.json",
]


def test_short_revision_is_rejected(tmp_path: Path) -> None:
    repo, revision = _checkout(tmp_path)
    with pytest.raises(ValueError, match="full Git commit"):
        _load_gate().verify_bundle(repo, _bundle(tmp_path, ASSETS), revision[:12])


def test_checkout_at_another_revision_is_rejected(tmp_path: Path) -> None:
    repo, _ = _checkout(tmp_path)
    with pytest.raises(ValueError, match="clean and at the release revision"):
        _load_gate().verify_bundle(repo, _bundle(tmp_path, ASSETS), "0" * 40)


def test_dirty_checkout_is_rejected(tmp_path: Path) -> None:
    repo, revision = _checkout(tmp_path)
    (repo / "untracked.txt").write_text("local change\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clean and at the release revision"):
        _load_gate().verify_bundle(repo, _bundle(tmp_path, ASSETS), revision)


@pytest.mark.parametrize("version", ["6.0.0rc1", "6.0", "06.0.0", "6.0.0.dev1"])
def test_unstable_version_is_rejected(tmp_path: Path, version: str) -> None:
    repo, revision = _checkout(tmp_path, version)
    with pytest.raises(ValueError, match="stable package version"):
        _load_gate().verify_bundle(repo, _bundle(tmp_path, ASSETS), revision)


@pytest.mark.parametrize(
    "names",
    [
        ASSETS[:-1],
        [*ASSETS, "notes.txt"],
        [name.replace("6.0.0", "5.4.1") for name in ASSETS],
    ],
    ids=["missing", "unexpected", "wrong-version"],
)
def test_bundle_asset_set_must_be_exact(tmp_path: Path, names: list[str]) -> None:
    repo, revision = _checkout(tmp_path)
    with pytest.raises(ValueError, match="missing or unexpected assets"):
        _load_gate().verify_bundle(repo, _bundle(tmp_path, names), revision)


def test_symlinked_asset_is_rejected(tmp_path: Path) -> None:
    repo, revision = _checkout(tmp_path)
    bundle = _bundle(tmp_path, ASSETS[1:])
    target = tmp_path / "elsewhere.whl"
    target.write_bytes(b"placeholder")
    (bundle / ASSETS[0]).symlink_to(target)
    with pytest.raises(ValueError, match="regular files"):
        _load_gate().verify_bundle(repo, bundle, revision)


def test_main_reports_failure_with_exit_status_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, revision = _checkout(tmp_path)
    bundle = _bundle(tmp_path, ASSETS[:-1])
    monkeypatch.setattr(
        sys, "argv", ["check_release_bundle.py", str(repo), str(bundle), revision]
    )
    with pytest.raises(SystemExit) as excinfo:
        _load_gate().main()
    assert excinfo.value.code == 1
    assert "Release bundle verification failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("version", "tag"),
    [
        ("6.0.0", "v6.0.0"),
        ("2026.12.12", "v2026.12.12"),
        ("2028.2.9", "v2028.02.09"),
        ("2028.2.29.1", "v2028.02.29.1"),
    ],
)
def test_release_filename_tag_matches_package_version(version: str, tag: str) -> None:
    from gnn.release_version import is_release_tag, tag_for_package_version

    assert tag_for_package_version(version) == tag
    assert is_release_tag(tag)
    assert is_release_tag("v5.0.3-rc1")


@pytest.mark.parametrize(
    ("version", "tag"),
    [
        ("2026.02.09", "v2026.2.9"),
        ("2026.2.29", "v2026.02.29"),
        ("2026.13.12", "v2026.13.12"),
        ("2026.12.12.0", "v2026.12.12.0"),
        ("2026.12.12.01", "v2026.12.12.01"),
        ("2026.12.12.dev1", "v2026.12.12.dev1"),
    ],
)
def test_release_version_rejects_invalid_calendar_spelling(
    version: str, tag: str
) -> None:
    from gnn.release_version import is_release_tag, tag_for_package_version

    with pytest.raises(ValueError):
        tag_for_package_version(version)
    assert not is_release_tag(tag)


def _archives(revision: str) -> list[str]:
    return [
        "GNN-v6.0.0-offline-web.zip",
        f"GNN-v6.0.0-source-{revision[:8]}.tar.gz",
        "GNN-v6.0.0-web.tar.gz",
    ]


@pytest.mark.parametrize("extended", [False, True])
def test_release_inventory_with_and_without_archives(
    tmp_path: Path, extended: bool
) -> None:
    gate = _load_gate()
    revision = "a" * 40
    archives = _archives(revision) if extended else []
    names = [*ASSETS, *archives, "SHA256SUMS"]
    bundle = _bundle(tmp_path, names)
    receipt = {}
    if extended:
        receipt["additional_downloads"] = {
            name: gate.digest(bundle / name) for name in archives
        }
    (bundle / gate.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
    files, parsed = gate.read_assets(bundle, set(ASSETS), "v6.0.0", revision)
    assert set(files) == set(names)
    assert parsed == receipt


@pytest.mark.parametrize(
    "defect",
    [
        "partial",
        "omitted",
        "absent",
        "incomplete",
        "foreign",
        "wrong-sha",
        "link",
        "null",
    ],
)
def test_unqualified_downloads_are_rejected(tmp_path: Path, defect: str) -> None:
    gate = _load_gate()
    repo, revision = _checkout(tmp_path)
    archives = _archives(revision)
    bundle = _bundle(tmp_path, [*ASSETS, *archives])
    downloads = {name: gate.digest(bundle / name) for name in archives}
    receipt = {"additional_downloads": downloads}
    first = bundle / archives[0]
    match = "complete archive set"
    if defect == "partial":
        first.unlink()
        match = "missing or unexpected"
    elif defect == "omitted":
        receipt.clear()
    elif defect == "absent":
        for name in archives:
            (bundle / name).unlink()
    elif defect == "incomplete":
        downloads.pop(first.name)
    elif defect == "foreign":
        foreign = "GNN-v6.0.0-source-bad-revision.tar.gz"
        (bundle / archives[1]).rename(bundle / foreign)
        downloads[foreign] = downloads.pop(archives[1])
        match = "missing or unexpected"
    elif defect == "wrong-sha":
        first.write_bytes(b"changed after qualification")
        match = "hash differs"
    elif defect == "link":
        first.unlink()
        first.symlink_to(bundle / archives[1])
        match = "regular files"
    elif defect == "null":
        receipt = {"additional_downloads": None}
    (bundle / gate.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        gate.verify_bundle(repo, bundle, revision)
