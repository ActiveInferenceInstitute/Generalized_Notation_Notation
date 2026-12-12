"""Exercise installed CLI metadata and lazy imports in a fresh process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast


def _metadata(root: Path, name: str, claims: str) -> None:
    dist = root / f"{name}-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
    )
    (dist / "entry_points.txt").write_text("[gnn.cli]\n" + claims)


def _run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    source = Path(__file__).resolve().parents[2] / "src"
    return subprocess.run(
        [sys.executable, "-m", "gnn.cli", *args],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), str(source)])),
        timeout=30,
        capture_output=True,
        text=True,
    )


def test_only_the_selected_command_imports_code(tmp_path: Path) -> None:
    _metadata(
        tmp_path,
        "inspection",
        "inspect-model = inspector:main\nparse = inspector:main\n",
    )
    (tmp_path / "inspector.py").write_text(
        "from pathlib import Path\nimport json\nPath('loaded').touch()\n"
        "def main(args):\n    print(json.dumps(args))\n    return 2\n"
    )
    help_text = _run(tmp_path, "--help")
    assert help_text.returncode == 0 and "inspect-model" in help_text.stdout
    document = json.loads(_run(tmp_path, "capabilities", "--json").stdout)["data"]
    assert "inspect-model" in document["plugins"]["gnn.cli"]
    assert "parse" not in document["plugins"]["gnn.cli"]
    assert _run(tmp_path, "parse", "--help").returncode == 0
    assert not (tmp_path / "loaded").exists()
    args = ["--help", "--json", "--", "a b", "-v"]
    result = _run(tmp_path, "-v", "inspect-model", *args)
    assert result.returncode == 2 and json.loads(result.stdout) == args
    assert (tmp_path / "loaded").exists()


def test_ambiguous_and_malformed_commands_are_never_loaded(tmp_path: Path) -> None:
    _metadata(tmp_path, "one", "lookup = inspector:main\nbad = inspector\n")
    _metadata(tmp_path, "two", "lookup = other:main\n")
    (tmp_path / "inspector.py").write_text(
        "from pathlib import Path\nPath('loaded').touch()\n"
    )
    document = json.loads(_run(tmp_path, "capabilities", "--json").stdout)["data"]
    assert {"bad", "lookup"} <= set(document["plugins"]["unavailable_commands"])
    for name in ["lookup", "bad"]:
        result = _run(tmp_path, name, "--json")
        assert result.returncode == 1
        assert json.loads(result.stdout)["error"]["code"] == "plugin_error"
    assert not (tmp_path / "loaded").exists()


@pytest.mark.parametrize("target", ["absent:main", "broken:flag", "broken:main"])
def test_unusable_commands_report_an_error(tmp_path: Path, target: str) -> None:
    _metadata(tmp_path, "badinstall", f"lookup = {target}\n")
    (tmp_path / "broken.py").write_text("flag = 0\ndef main(args): return True\n")
    result = _run(tmp_path, "lookup", "--json")
    assert result.returncode == 1
    assert json.loads(result.stdout)["meta"]["command"] == "lookup"
