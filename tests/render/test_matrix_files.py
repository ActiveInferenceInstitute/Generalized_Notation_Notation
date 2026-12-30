"""Matrices kept in ``.npy`` files: reading, refusing and rendering them."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gnn.extract.pomdp_extractor import (
    GNNExtractionError,
    extract_pomdp_from_content,
    extract_pomdp_from_file,
)
from gnn.render.jax.jax_renderer import render_gnn_to_jax
from gnn.render.pomdp_processor import POMDPRenderProcessor
from gnn.render.pymdp.pymdp_renderer import render_gnn_to_pymdp
from gnn.schema import validate_matrix_dimensions
from gnn.schema.parser import parse_state_space
from gnn.utils.runtime_safety import matrix_file
from gnn.utils.runtime_safety.matrix_file import (
    MatrixFileError,
    MatrixFileReference,
    find_matrix_files,
    load_matrix_file,
    parse_matrix_file_reference,
    write_matrix_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "pymdp_spec_generator", PROJECT_ROOT / "scripts" / "pymdp_spec_generator.py"
)
assert _SPEC is not None and _SPEC.loader is not None
generator = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(generator)

DIGEST = "0" * 64


def _rendered_spec(path: Path, output: Path) -> dict:
    space = extract_pomdp_from_file(path, strict_validation=True)
    assert space is not None
    return POMDPRenderProcessor(output)._pomdp_to_gnn_spec(space)


def test_other_values_are_not_references() -> None:
    assert parse_matrix_file_reference("{(0.5, 0.5)}") is None
    assert parse_matrix_file_reference("identity(3)") is None


@pytest.mark.parametrize(
    "text",
    [
        "@file()",
        '@file("B.npy")',
        '@file("B.npy", sha256="abc")',
        f'@file("/tmp/B.npy", sha256="{DIGEST}")',
        f'@file("../B.npy", sha256="{DIGEST}")',
        f'@file("a/../../B.npy", sha256="{DIGEST}")',
        f'@file("C:/B.npy", sha256="{DIGEST}")',
        f'@file("a\\\\B.npy", sha256="{DIGEST}")',
        f'@file("B.pkl", sha256="{DIGEST}")',
    ],
)
def test_malformed_or_escaping_references_raise(text: str) -> None:
    with pytest.raises(MatrixFileError):
        parse_matrix_file_reference(text)


def test_file_model_equals_text_model(tmp_path: Path) -> None:
    text = tmp_path / "text.md"
    text.write_text(generator.generate_gnn_file(4, 5), encoding="utf-8")
    filed = generator.write_gnn_file_with_tables(tmp_path / "filed", 4, 5)
    expected = extract_pomdp_from_file(text, strict_validation=True)
    actual = extract_pomdp_from_file(filed, strict_validation=True)
    assert expected is not None and actual is not None
    for name in ("A_matrix", "B_matrix", "C_vector", "D_vector"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), atol=1e-6
        )
        assert isinstance(getattr(actual, name), list)


def test_changed_table_is_refused(tmp_path: Path) -> None:
    path = generator.write_gnn_file_with_tables(tmp_path, 4, 5)
    np.save(tmp_path / "tables" / "B_N4.npy", np.zeros((4, 4, 4)))
    with pytest.raises(GNNExtractionError, match="SHA-256"):
        extract_pomdp_from_file(path, on_error="raise")


def test_reference_needs_the_specification_folder(tmp_path: Path) -> None:
    path = generator.write_gnn_file_with_tables(tmp_path, 4, 5)
    with pytest.raises(GNNExtractionError, match="folder"):
        extract_pomdp_from_content(path.read_text(encoding="utf-8"), on_error="raise")


def test_symlink_out_of_the_folder_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.npy"
    digest = write_matrix_file(np.eye(2), outside)
    root = tmp_path / "root"
    root.mkdir()
    (root / "inside.npy").symlink_to(outside)
    with pytest.raises(MatrixFileError, match="leaves"):
        load_matrix_file(MatrixFileReference("inside.npy", digest), root)
    assert find_matrix_files(f'A=@file("inside.npy", sha256="{digest}")', root) == {}


@pytest.mark.parametrize(
    "array",
    [
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
        np.array([[True, False]]),
        np.array([[1 + 2j]]),
        np.array([["a"]]),
        np.array(1.0),
        np.zeros((0, 2)),
    ],
)
def test_unusable_arrays_are_refused(tmp_path: Path, array: np.ndarray) -> None:
    digest = write_matrix_file(array, tmp_path / "x.npy")
    with pytest.raises(MatrixFileError):
        load_matrix_file(MatrixFileReference("x.npy", digest), tmp_path)


def test_pickled_and_non_npy_data_are_refused(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    (tmp_path / "y.npy").write_bytes(b"not an array")
    for name in ("x.npy", "y.npy"):
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        with pytest.raises(MatrixFileError, match="plain"):
            load_matrix_file(MatrixFileReference(name, digest), tmp_path)


def test_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = write_matrix_file(np.zeros(9, dtype=np.int8), tmp_path / "x.npy")
    monkeypatch.setattr(matrix_file, "MATRIX_FILE_MAX_ELEMENTS", 8)
    with pytest.raises(MatrixFileError, match="limit"):
        load_matrix_file(MatrixFileReference("x.npy", digest), tmp_path)


def test_declared_shape_is_checked(tmp_path: Path) -> None:
    path = generator.write_gnn_file_with_tables(tmp_path, 4, 5)
    good = path.read_text(encoding="utf-8")
    variables, _ = parse_state_space(good)
    assert validate_matrix_dimensions(good, variables, file_path=str(path)) == []

    unknown = validate_matrix_dimensions(good, variables)
    assert {error.code for error in unknown} == {"GNN-W005"}

    path.write_text(good.replace("A[4,4,", "A[5,4,"), encoding="utf-8")
    changed = path.read_text(encoding="utf-8")
    variables, _ = parse_state_space(changed)
    errors = validate_matrix_dimensions(changed, variables, file_path=str(path))
    assert [error.code for error in errors] == ["GNN-E002"]
    with pytest.raises(GNNExtractionError, match="declared 5x4"):
        extract_pomdp_from_file(path, on_error="raise")


def test_invalid_probabilities_in_a_file_are_refused(tmp_path: Path) -> None:
    path = generator.write_gnn_file_with_tables(tmp_path, 4, 5)
    old = hashlib.sha256((tmp_path / "tables/A_N4.npy").read_bytes()).hexdigest()
    new = write_matrix_file(np.full((4, 4), 0.9), tmp_path / "tables/A_N4.npy")
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), "utf-8")
    with pytest.raises(ValueError):
        _rendered_spec(path, tmp_path / "out")


def test_ordinary_models_stay_self_contained(tmp_path: Path) -> None:
    spec = _rendered_spec(
        generator.write_gnn_file_with_tables(tmp_path, 4, 5), tmp_path / "out"
    )
    for render, name in ((render_gnn_to_jax, "j.py"), (render_gnn_to_pymdp, "p.py")):
        target = tmp_path / "scripts" / name
        assert render(spec, target)[0]
        source = target.read_text(encoding="utf-8")
        assert "_read_table" not in source
        assert "restore_external_arrays" not in source
    assert list((tmp_path / "scripts").glob("*.npy")) == []


def test_large_tables_go_beside_the_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lowered limit exercises the file path on a model small enough to run."""
    import gnn.render.jax.jax_model_generator as jax_generator

    spec = _rendered_spec(
        generator.write_gnn_file_with_tables(tmp_path, 4, 5), tmp_path / "out"
    )
    embedded = tmp_path / "embedded" / "model.py"
    assert render_gnn_to_jax(spec, embedded)[0]
    monkeypatch.setattr(matrix_file, "EMBED_MAX_ELEMENTS", 32)
    monkeypatch.setattr(jax_generator, "EMBED_MAX_ELEMENTS", 32)

    filed = tmp_path / "filed" / "model.py"
    assert render_gnn_to_jax(spec, filed)[0]
    (table,) = filed.parent.glob("*.npy")

    def params(script: Path) -> dict:
        module_spec = importlib.util.spec_from_file_location(
            f"rendered_{script.parent.name}", script
        )
        assert module_spec is not None and module_spec.loader is not None
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module.create_params()

    expected, actual = params(embedded), params(filed)
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(np.asarray(actual[name]), np.asarray(value))

    pymdp_script = tmp_path / "pymdp_runner" / "model.py"
    assert render_gnn_to_pymdp(spec, pymdp_script)[0]
    assert "restore_external_arrays" in pymdp_script.read_text(encoding="utf-8")
    result = subprocess.run(  # nosec B603 - the script this test rendered
        [sys.executable, str(pymdp_script)],
        cwd=tmp_path,
        env={
            **os.environ,
            "GNN_PROJECT_ROOT": str(PROJECT_ROOT),
            "PYMDP_OUTPUT_DIR": str(tmp_path / "sim"),
        },
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]

    np.save(table, np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="does not match"):
        params(filed)


def test_run_view_carries_tables(tmp_path: Path) -> None:
    from gnn.utils.runtime_safety.run_context import ModelRef, RunContext

    def reference(path: Path, stem: str) -> ModelRef:
        return ModelRef(
            source_path=str(path),
            relative_path=path.name,
            model_id=stem,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            artifact_stem=stem,
            steps=(11,),
        )

    def tables(*paths: Path) -> dict[str, Path]:
        return RunContext._matrix_files(
            tuple(reference(path, f"m{index}") for index, path in enumerate(paths))
        )

    first = generator.write_gnn_file_with_tables(tmp_path / "one", 4, 5)
    same = generator.write_gnn_file_with_tables(tmp_path / "two", 4, 9)
    other = generator.write_gnn_file_with_tables(tmp_path / "three", 4, 5, 0.7)
    assert set(tables(first, same)) == {
        f"tables/{name}_N4.npy" for name in ("A", "B", "C", "D")
    }
    with pytest.raises(ValueError, match="different tables"):
        tables(first, other)


def test_cli_render_stages_sibling_matrix_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from gnn.cli import main as cli_main

    model_dir = tmp_path / "model"
    model_path = generator.write_gnn_file_with_tables(model_dir, 4, 5)
    out_file = tmp_path / "out" / "rendered_jax.py"

    rc = cli_main(
        [
            "render",
            str(model_path),
            "-f",
            "jax",
            "-o",
            str(out_file),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    payload = json.loads(captured.out)
    assert payload["status"] == "success"
    assert out_file.is_file()


def test_cli_render_refuses_escaping_matrix_file_symlink(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gnn.cli import main as cli_main

    model_dir = tmp_path / "model"
    model_path = generator.write_gnn_file_with_tables(model_dir, 4, 5)
    table_path = model_dir / "tables" / "B_N4.npy"
    outside = tmp_path / "outside_B.npy"
    outside.write_bytes(table_path.read_bytes())
    table_path.unlink()
    table_path.symlink_to(outside)

    out_file = tmp_path / "out" / "rendered_jax.py"
    rc = cli_main(
        [
            "render",
            str(model_path),
            "-f",
            "jax",
            "-o",
            str(out_file),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc != 0
    assert not out_file.exists()
