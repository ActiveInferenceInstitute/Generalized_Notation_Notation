"""Matrices kept in ``.npy`` files: reading, refusing and rendering them."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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


def test_parse_cli_resolves_tables_and_reports_parameter_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gnn import cli

    monkeypatch.chdir(tmp_path)
    model = generator.write_gnn_file_with_tables(tmp_path / "model", 4, 5)
    table = model.parent / "tables/B_N4.npy"
    argv = ["parse", str(model), "--json"]
    assert cli.main(argv) == cli.EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)["data"]
    assert payload["errors"] == []
    assert payload["pomdp"]["num_actions"] == 4
    assert payload["pomdp"]["B_matrix"] == np.load(table, allow_pickle=False).tolist()

    write_matrix_file(np.zeros((4, 4, 4)), table)
    assert cli.main(argv) == cli.EXIT_WARNING
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "warning"
    assert "pomdp" not in envelope["data"]
    (error,) = envelope["data"]["errors"]
    assert error["code"] == "GNN-E006" and error["file"] == str(model)
    assert "SHA-256" in error["message"] and error["line"] > 0


@pytest.mark.parametrize("framework", ["jax", "pymdp"])
def test_render_cli_keeps_input_and_publishes_relocatable_tables(
    framework: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gnn import cli
    from gnn.render.jax import jax_model_generator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(matrix_file, "EMBED_MAX_ELEMENTS", 32)
    monkeypatch.setattr(jax_model_generator, "EMBED_MAX_ELEMENTS", 32)
    model = generator.write_gnn_file_with_tables(tmp_path / "models", 4, 5)
    (model.parent / "other.md").write_text("Unselected model", encoding="utf-8")
    write_matrix_file(np.ones(2), model.parent / "extra.npy")
    output = tmp_path / "export" / "renamed.py"
    argv = ["render", str(model), "-f", framework, "-o", str(output)]
    assert cli.main([*argv, "--json"]) == cli.EXIT_SUCCESS
    result = json.loads(capsys.readouterr().out)["data"]
    view = Path(result["render_dir"]) / "input"
    assert (view / model.name).read_bytes() == model.read_bytes()
    assert not (view / "other.md").exists()
    assert not (view / "extra.npy").exists()
    for table in (model.parent / "tables").glob("*.npy"):
        assert (view / "tables" / table.name).read_bytes() == table.read_bytes()
    script = output.read_text(encoding="utf-8")
    tables = list(output.parent.glob("*.npy"))
    assert tables
    for table in tables:
        assert table.name in script
        assert hashlib.sha256(table.read_bytes()).hexdigest() in script
        assert (
            table.read_bytes()
            == (Path(result["artifact"]).parent / table.name).read_bytes()
        )
    # A plain re-export can share identical tables without retaining scratch.
    before = set(output.parent.iterdir())
    assert cli.main(argv) == cli.EXIT_SUCCESS
    assert set(output.parent.iterdir()) == before
    assert not list(output.parent.glob("gnn-render-*"))

    tables[0].write_bytes(b"caller-owned table")
    output.write_bytes(b"prior script")
    assert cli.main(argv) == cli.EXIT_ERROR
    assert output.read_bytes() == b"prior script"
    assert tables[0].read_bytes() == b"caller-owned table"
    assert set(output.parent.iterdir()) == before


@pytest.mark.parametrize("relative", ["missing.npy", "../outside.npy"])
def test_render_cli_refuses_invalid_tables_before_publication(
    tmp_path: Path, relative: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from gnn import cli

    model = generator.write_gnn_file_with_tables(tmp_path / "model", 4, 5)
    (tmp_path / "outside.npy").write_bytes(
        (model.parent / "tables/B_N4.npy").read_bytes()
    )
    text = model.read_text(encoding="utf-8").replace("tables/B_N4.npy", relative)
    model.write_text(text, encoding="utf-8")
    target = tmp_path / "export" / "out.py"
    assert (
        cli.main(["render", str(model), "-f", "jax", "-o", str(target), "--json"])
        == cli.EXIT_ERROR
    )
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "render_error" and relative in error["message"]
    assert not list(target.parent.iterdir())


@pytest.mark.parametrize("destination", ["source", "table", "hardlink", "symlink"])
def test_render_cli_preserves_model_inputs(
    tmp_path: Path, destination: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The exported script cannot replace the source or a referenced table."""
    from gnn import cli

    model = generator.write_gnn_file_with_tables(tmp_path / "model", 4, 5)
    table = model.parent / "tables/B_N4.npy"
    target = model if destination == "source" else table
    if destination == "hardlink":
        target = tmp_path / "other.py"
        target.hardlink_to(table)
    elif destination == "symlink":
        target = tmp_path / "other.py"
        target.symlink_to(model)
    originals = {path: path.read_bytes() for path in (model, table, target)}
    before = set(tmp_path.rglob("*"))

    argv = ["render", str(model), "-f", "pymdp", "-o", str(target), "--json"]
    assert cli.main(argv) == cli.EXIT_ERROR
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "render_error" and "model input" in error["message"]
    assert set(tmp_path.rglob("*")) == before
    for path, original in originals.items():
        assert path.read_bytes() == original
    if destination == "symlink":
        assert target.is_symlink()
    if destination == "hardlink":
        assert target.samefile(table)


@pytest.mark.parametrize("problem", ["malformed", "nonfinite", "shape"])
def test_render_cli_rejects_invalid_optional_table(
    tmp_path: Path, problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A matched digest must not allow PyMDP to silently discard a declared E."""
    from gnn import cli

    model = generator.write_gnn_file_with_tables(tmp_path / "model", 4, 5)
    table = model.parent / "tables/E.npy"
    if problem == "malformed":
        table.write_bytes(b"not a numpy array")
    elif problem == "nonfinite":
        write_matrix_file([0.25, 0.25, np.nan, 0.25], table)
    else:
        write_matrix_file([0.5, 0.5], table)
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    source = model.read_text(encoding="utf-8")
    source = source.replace("## StateSpaceBlock", "## StateSpaceBlock\nE[4,type=float]")
    source = source.replace(
        "## Equations", f'E=@file("tables/E.npy", sha256="{digest}")\n\n## Equations'
    )
    model.write_text(source, encoding="utf-8")
    output = tmp_path / "export" / "out.py"
    argv = ["render", str(model), "-f", "pymdp", "-o", str(output), "--json"]
    assert cli.main(argv) == cli.EXIT_ERROR
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "render_error"
    assert "GNN-E006" in error["message"] and "tables/E.npy" in error["message"]
    assert not list(output.parent.iterdir())
