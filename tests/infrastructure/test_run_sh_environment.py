"""``run.sh`` gives every gate command an absolute source root.

A relative ``PYTHONPATH=src`` resolves against each child's working
directory, so a test that starts Python elsewhere imports another checkout's
``gnn`` (or an editable install) instead of the checkout under test. These
controls run a copy of the real script from an unrelated directory with a
recording ``uv`` executable and check the environment every gate command
receives.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_PIN = re.search(r'UV_GATE_VERSION="([^"]+)"', (ROOT / "run.sh").read_text("utf-8"))
assert _PIN is not None
UV_GATE_VERSION = _PIN.group(1)


@pytest.fixture
def recorded_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout holding ``run.sh`` and a ``uv`` that records its environment."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copy(ROOT / "run.sh", checkout / "run.sh")
    tools = tmp_path / "tools"
    tools.mkdir()
    recorder = tools / "uv"
    recorder.write_text(
        "#!/bin/sh\n"
        # The gate asks for the version before it runs any command.
        f'[ "$1" = --version ] && {{ echo "uv {UV_GATE_VERSION}"; exit 0; }}\n'
        'printf "%s|%s|%s\\n" "$PWD" "${PYTHONPATH-<unset>}" "$*"'
        ' >> "$RECORDED_GATE_ENVIRONMENT"\n'
    )
    recorder.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv(
        "RECORDED_GATE_ENVIRONMENT", str(tmp_path / "gate-environment.log")
    )
    return checkout


@pytest.mark.parametrize("inherited", [None, "inherited-entry"])
def test_gate_commands_receive_an_absolute_source_root(
    recorded_checkout: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inherited: str | None,
) -> None:
    if inherited is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", inherited)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    completed = subprocess.run(
        ["bash", str(recorded_checkout / "run.sh"), "acceptance"],
        cwd=elsewhere,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    log = Path(os.environ["RECORDED_GATE_ENVIRONMENT"])
    records = [line.split("|", 2) for line in log.read_text().splitlines()]
    # One frozen sync, then the acceptance command itself.
    assert [record[2].split()[:2] for record in records] == [
        ["sync", "--frozen"],
        ["run", "--frozen"],
    ]
    source_root = str(recorded_checkout.resolve() / "src")
    expected = (
        source_root if inherited is None else f"{source_root}{os.pathsep}{inherited}"
    )
    for working_directory, pythonpath, _arguments in records:
        assert Path(working_directory).resolve() == recorded_checkout.resolve()
        assert pythonpath == expected
        assert Path(pythonpath.split(os.pathsep)[0]).is_absolute()
