"""Tests for scripts/check_distribution_artifacts.py, the wheel/sdist parity gate.

installed-platforms.yml uses this gate to accept a direct wheel, a wheel rebuilt
from the sdist, and the sdist itself. The fixtures build small synthetic
distributions. Identical wheels with matching sdist metadata pass. Each guarded
defect is rejected: differing members, a missing PEP 561 marker, RECORD
digest/ownership errors, duplicate or unsafe member paths, and sdist PKG-INFO
drift.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest

from tests.helpers import load_module_from_path

REPO_ROOT = Path(__file__).resolve().parents[2]
DIST_INFO = "demo-1.0.dist-info"
METADATA = (
    b"Metadata-Version: 2.4\nName: demo\nVersion: 1.0\n"
    b"Requires-Python: >=3.12\nRequires-Dist: numpy\nProvides-Extra: dev\n"
)
NODE = "gnn/execute/rxinfer/HalfspaceNode.jl"
COURSE = "docs/rxinfer/multiagent_trajectory_planning/HalfspaceNode.jl"
NATIVE = {
    f"gnn/execute/{path}": b"# native input\n"
    for path in (
        "rxinfer/Project.toml",
        "rxinfer/inference/Project.toml",
        "rxinfer/inference/Manifest.toml",
        "rxinfer/inference/src/GnnRxInferModels.jl",
        "rxinfer/Manifest.toml",
        "rxinfer/src/GnnRxInferModels.jl",
        "rxinfer/test_models.jl",
        "rxinfer/rxinfer_runner.jl",
        "rxinfer/HalfspaceNode.jl",
        "activeinference_jl/Project.toml",
        "activeinference_jl/Manifest.toml",
        "activeinference_jl/activeinference_runner.jl",
        "activeinference_jl/test_runner.jl",
    )
}
MEMBERS = {
    "gnn/__init__.py": b"VERSION = '1.0'\n",
    "gnn/py.typed": b"",
    **NATIVE,
    f"{DIST_INFO}/METADATA": METADATA,
}


def _load_gate() -> ModuleType:
    return load_module_from_path(
        "check_distribution_artifacts",
        REPO_ROOT / "scripts" / "check_distribution_artifacts.py",
    )


def _record_line(name: str, contents: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(contents).digest())
    return f"{name},sha256={digest.rstrip(b'=').decode()},{len(contents)}"


def _wheel(
    path: Path,
    members: dict[str, bytes] | None = None,
    record: str | None = None,
) -> Path:
    members = dict(MEMBERS if members is None else members)
    record_name = f"{DIST_INFO}/RECORD"
    if record is None:
        lines = [_record_line(name, data) for name, data in members.items()]
        record = "\n".join([*lines, f"{record_name},,"]) + "\n"
    with ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr(record_name, record)
    return path


def _sdist(
    path: Path,
    pkg_info: bytes = METADATA,
    *,
    course: bytes | None = NATIVE[NODE],
    source_override: dict[str, bytes] | None = None,
    duplicate: bool = False,
) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("demo-1.0/PKG-INFO")
        info.size = len(pkg_info)
        archive.addfile(info, io.BytesIO(pkg_info))
        owned = {f"src/{name}": body for name, body in NATIVE.items()}
        if course is not None:
            owned[COURSE] = course
        owned.update(source_override or {})
        for name, body in owned.items():
            entry = tarfile.TarInfo(f"demo-1.0/{name}")
            entry.size = len(body)
            archive.addfile(entry, io.BytesIO(body))
            if duplicate and name == COURSE:
                archive.addfile(entry, io.BytesIO(body))
    return path


def test_matching_distributions_pass_and_report(tmp_path: Path) -> None:
    gate = _load_gate()
    result = gate.verify_distributions(
        _wheel(tmp_path / "a.whl"),
        _wheel(tmp_path / "b.whl"),
        _sdist(tmp_path / "s.tar.gz"),
    )
    assert result["wheel_members_verified"] == len(MEMBERS) + 1
    assert result["pep561_marker"] == "gnn/py.typed"
    assert result["native_inputs_sha256"] == {
        name: hashlib.sha256(content).hexdigest() for name, content in NATIVE.items()
    }
    assert result["metadata"]["Name"] == ["demo"]
    assert set(result["artifacts_sha256"]) == {"wheel", "rebuilt_wheel", "sdist"}


def test_main_writes_the_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _load_gate()
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_distribution_artifacts.py",
            "--wheel",
            str(_wheel(tmp_path / "a.whl")),
            "--rebuilt-wheel",
            str(_wheel(tmp_path / "b.whl")),
            "--sdist",
            str(_sdist(tmp_path / "s.tar.gz")),
            "--receipt",
            str(receipt),
        ],
    )
    assert gate.main() == 0
    assert json.loads(receipt.read_text())["metadata"]["Version"] == ["1.0"]


def test_differing_wheel_members_fail(tmp_path: Path) -> None:
    changed = {**MEMBERS, "gnn/__init__.py": b"VERSION = '1.1'\n"}
    with pytest.raises(ValueError, match="direct and sdist wheels differ"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl"),
            _wheel(tmp_path / "b.whl", changed),
            _sdist(tmp_path / "s.tar.gz"),
        )


def test_missing_typing_marker_fails(tmp_path: Path) -> None:
    members = {k: v for k, v in MEMBERS.items() if k != "gnn/py.typed"}
    with pytest.raises(ValueError, match="py.typed"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl", members),
            _wheel(tmp_path / "b.whl", members),
            _sdist(tmp_path / "s.tar.gz"),
        )


def test_sdist_metadata_drift_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="PKG-INFO differs"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl"),
            _wheel(tmp_path / "b.whl"),
            _sdist(tmp_path / "s.tar.gz", METADATA.replace(b"1.0", b"2.0")),
        )


def test_record_digest_mismatch_fails(tmp_path: Path) -> None:
    lines = [_record_line(name, data) for name, data in MEMBERS.items()]
    lines[0] = _record_line("gnn/__init__.py", b"tampered")
    record = "\n".join([*lines, f"{DIST_INFO}/RECORD,,"]) + "\n"
    with pytest.raises(ValueError, match="RECORD digest or size differs"):
        _load_gate().wheel_inventory(_wheel(tmp_path / "a.whl", record=record))


def test_record_not_owning_every_member_fails(tmp_path: Path) -> None:
    lines = [_record_line(name, data) for name, data in MEMBERS.items()][1:]
    record = "\n".join([*lines, f"{DIST_INFO}/RECORD,,"]) + "\n"
    with pytest.raises(ValueError, match="does not own exactly"):
        _load_gate().wheel_inventory(_wheel(tmp_path / "a.whl", record=record))


def test_unsafe_member_path_fails(tmp_path: Path) -> None:
    members = {**MEMBERS, "../escape.py": b"x = 1\n"}
    with pytest.raises(ValueError, match="invalid member path"):
        _load_gate().wheel_inventory(_wheel(tmp_path / "a.whl", members))


def test_duplicate_member_fails(tmp_path: Path) -> None:
    path = _wheel(tmp_path / "a.whl")
    with pytest.warns(UserWarning, match="Duplicate name"):
        with ZipFile(path, "a") as archive:
            archive.writestr("gnn/__init__.py", b"again\n")
    with pytest.raises(ValueError, match="duplicate archive members"):
        _load_gate().wheel_inventory(path)


@pytest.mark.parametrize("omitted", NATIVE)
def test_matching_wheels_cannot_both_omit_native_inputs(
    tmp_path: Path, omitted: str
) -> None:
    members = {n: b for n, b in MEMBERS.items() if n != omitted}
    with pytest.raises(ValueError, match="native input"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl", members),
            _wheel(tmp_path / "b.whl", members),
            _sdist(tmp_path / "s.tar.gz"),
        )


@pytest.mark.parametrize("course", [None, b"# different rule"])
def test_both_wheels_must_match_course_owner(
    tmp_path: Path, course: bytes | None
) -> None:
    with pytest.raises(ValueError, match="HalfspaceNode"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl"),
            _wheel(tmp_path / "b.whl"),
            _sdist(tmp_path / "s.tar.gz", course=course),
        )


def test_rewritten_julia_manifest_fails_even_when_wheels_agree(tmp_path: Path) -> None:
    manifest = "src/gnn/execute/rxinfer/Manifest.toml"
    with pytest.raises(ValueError, match="Manifest.toml"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl"),
            _wheel(tmp_path / "b.whl"),
            _sdist(tmp_path / "s.tar.gz", source_override={manifest: b"different"}),
        )


def test_duplicate_course_entry_in_source_is_ambiguous(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate native input"):
        _load_gate().verify_distributions(
            _wheel(tmp_path / "a.whl"),
            _wheel(tmp_path / "b.whl"),
            _sdist(tmp_path / "s.tar.gz", duplicate=True),
        )
