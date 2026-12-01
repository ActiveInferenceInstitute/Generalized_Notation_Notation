"""Reader profile: GNN's model readers need only PyYAML and defusedxml.

A consumer that only reads models (parse, extract, classify, type check,
check importer pins, read model records and the capability manifest) should
not need the pipeline's scientific stack. ``gnn.capabilities.READER_PROFILE``
names those modules and the distributions they need. These tests run them in
a fresh interpreter whose import system refuses every third-party package
outside the profile, so they behave as in an installation that has only the
profile's requirements, and compare the result with the full installation.

Optional imports that the reader modules guard (matplotlib for type-check
plots, psutil for host metrics) are refused and must stay optional. NumPy is
needed only to extract linear-Gaussian models.
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from gnn.capabilities import READER_PROFILE
from gnn.model_record import read_model

pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = REPO_ROOT / "input" / "gnn_files"
_NOT_MODELS = {"README.md", "INDEX.md", "AGENTS.md"}

#: Distribution name -> top-level import name.
IMPORT_NAMES = {"pyyaml": "yaml", "defusedxml": "defusedxml", "numpy": "numpy"}

#: Modules a compiled extension registers on load (PyYAML's C loader).
EXTENSION_RUNTIME = {"cython_runtime"}

_PROBE = """
import contextlib, importlib, importlib.abc, io, json, sys
allowed = set(json.loads(sys.argv[1]))
modules = json.loads(sys.argv[2])
files = json.loads(sys.argv[3])
std = set(sys.stdlib_module_names)
refused = set()


class ReaderProfileFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in std or top == "gnn" or top in allowed or top.startswith("_"):
            return None
        refused.add(top)
        raise ModuleNotFoundError(f"outside the reader profile: {name}", name=name)


before = {name.split(".")[0] for name in sys.modules}
sys.meta_path.insert(0, ReaderProfileFinder())
for module in modules:
    importlib.import_module(module)
from gnn.capabilities import capabilities
from gnn.extract import extract_to_json
from gnn.model_record import read_model

records = {}
with contextlib.redirect_stdout(io.StringIO()):
    for path in files:
        records[path] = read_model(path)
        json.loads(extract_to_json(path))
    document = capabilities()
loaded = sorted(
    top
    for top in {name.split(".")[0] for name in sys.modules} - before
    if top not in std and top != "gnn" and not top.startswith("_")
)
print(json.dumps({"loaded": loaded, "refused": sorted(refused),
                  "records": records, "schema": document["schema"]}))
"""


def _corpus() -> list[Path]:
    return [
        path
        for path in sorted(CORPUS_ROOT.rglob("*.md"))
        if path.name not in _NOT_MODELS
    ]


def _full_install_records() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for path in _corpus():
            # The probe reports records as JSON, so compare JSON forms.
            records[str(path)] = json.loads(json.dumps(read_model(path)))
    return records


@pytest.fixture(scope="module")
def full_records() -> dict[str, dict[str, Any]]:
    return _full_install_records()


def _run_profile(distributions: tuple[str, ...], files: list[str]) -> dict[str, Any]:
    allowed = [IMPORT_NAMES[name] for name in distributions]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            json.dumps(allowed),
            json.dumps(list(READER_PROFILE["modules"])),
            json.dumps(files),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, (
        f"reader profile probe failed (rc={result.returncode})\n"
        f"stderr: {result.stderr[-4000:]}"
    )
    payload: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
    return payload


def _is_continuous(record: dict[str, Any]) -> bool:
    return "continuous" in (record.get("model_kinds") or [])


def test_profile_declares_known_distributions() -> None:
    assert set(READER_PROFILE["requires"]) == {"pyyaml", "defusedxml"}
    assert READER_PROFILE["continuous_extraction_requires"] == ("numpy",)
    for name in (
        *READER_PROFILE["requires"],
        *READER_PROFILE["continuous_extraction_requires"],
    ):
        assert name in IMPORT_NAMES, name


def test_reader_profile_reads_discrete_models_like_the_full_install(
    full_records: dict[str, dict[str, Any]],
) -> None:
    files = [
        path for path, record in full_records.items() if not _is_continuous(record)
    ]
    assert len(files) >= 20
    payload = _run_profile(READER_PROFILE["requires"], files)
    allowed = {IMPORT_NAMES[name] for name in READER_PROFILE["requires"]}
    assert set(payload["loaded"]) <= allowed | EXTENSION_RUNTIME, payload["loaded"]
    assert {"yaml", "defusedxml"} <= set(payload["loaded"])
    # Guarded optional imports are refused and stay optional.
    assert "numpy" not in payload["loaded"]
    assert payload["schema"] == "gnn-capabilities/v1"
    for path in files:
        assert payload["records"][path] == full_records[path], path


def test_continuous_extraction_needs_only_numpy_in_addition(
    full_records: dict[str, dict[str, Any]],
) -> None:
    files = [path for path, record in full_records.items() if _is_continuous(record)]
    assert files, "the corpus has linear-Gaussian models"
    with_numpy = _run_profile(
        (
            *READER_PROFILE["requires"],
            *READER_PROFILE["continuous_extraction_requires"],
        ),
        files,
    )
    assert "numpy" in with_numpy["loaded"]
    for path in files:
        assert with_numpy["records"][path] == full_records[path], path

    without_numpy = _run_profile(READER_PROFILE["requires"], files)
    assert "numpy" in without_numpy["refused"]
    for path in files:
        record = without_numpy["records"][path]
        assert record["extraction"] is None, path
        assert record["model_kinds"] is None, path
        assert any("numpy" in error for error in record["extraction_errors"]), path
        # Parsing, compliance and the type checker need no NumPy.
        expected = full_records[path]
        assert record["model"] == expected["model"], path
        assert record["compliance"] == expected["compliance"], path
        assert record["typecheck"] == expected["typecheck"], path
