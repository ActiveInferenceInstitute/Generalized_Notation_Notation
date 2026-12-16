"""Physical source selection is separate from the installed Lean runner and FEP runtime."""

import inspect
import json
from hashlib import sha256

import pytest

from gnn.execute import executor
from gnn.execute.lean import lean_runner as runner
from gnn.execute.subprocess_envelope import NEVER_STARTED


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    """Record the selected paths at the bridge boundary without importing a model."""
    calls = []

    def verify(document, source, receipt, model, _warnings, timeout, **_kwargs):
        calls.append((document, source, timeout))
        payload = {
            "schema_version": 2,
            "document": sha256(document.read_bytes()).hexdigest(),
            "model_family": model,
            "extracted_family": model,
            "toolchain": {"lean": "Lean 4"},
            "status": "ok",
            "warnings": [],
        }
        receipt.write_text(json.dumps(payload))
        return {"success": True, "receipt": payload}

    monkeypatch.setattr(runner, "resolve_fep_formal_root", lambda: tmp_path / "fep")
    monkeypatch.setattr(runner, "_verify_document_impl", verify)
    return calls


@pytest.mark.parametrize("timeout", [None, 42])
def test_batch_forwards_explicit_checkout_for_each_document(
    tmp_path, monkeypatch, make_lean_checkout, dispatch, timeout
):
    source = make_lean_checkout(tmp_path / "selected source")
    monkeypatch.chdir(make_lean_checkout(tmp_path / "other"))
    target = tmp_path / "inputs"
    paths = [target / group / "controller.md" for group in ("one", "two")]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_text("## GNNSection\n")
    parameter = inspect.signature(runner.run_lean_scripts).parameters["gnn_root"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert runner.run_lean_scripts(
        target, tmp_path / "output", True, False, timeout, gnn_root=source
    )
    assert dispatch == [
        (path.resolve(), source.resolve(), timeout or 1800) for path in paths
    ]


def test_executor_forwards_selected_checkout(
    tmp_path, monkeypatch, make_lean_checkout, dispatch
):
    source = make_lean_checkout(tmp_path / "source")
    document = tmp_path / "example.md"
    document.write_text("## GNNSection\n")
    monkeypatch.setattr(
        executor,
        "_runner_state",
        lambda _: executor._RunnerState(True, runner.run_lean_scripts),
    )
    result = executor.GNNExecutor(str(tmp_path / "output")).execute_gnn_model(
        str(document), "lean", {"gnn_root": str(source), "timeout": 52}
    )
    assert result["success"]
    assert dispatch == [(document.resolve(), source.resolve(), 52)]


@pytest.mark.parametrize("bad", ["", "  ", "missing", "partial", "escaped", False])
def test_invalid_explicit_root_never_selects_another_checkout(
    tmp_path, monkeypatch, make_lean_checkout, dispatch, bad
):
    valid = make_lean_checkout(tmp_path / "cwd")
    monkeypatch.chdir(valid)
    make_lean_checkout(valid / "partial")
    (valid / "partial/src/gnn/schema/__init__.py").unlink()
    if bad == "escaped":
        (valid / "escaped").mkdir()
        (valid / "escaped/src").symlink_to(valid / "src", target_is_directory=True)
    record = runner.verify_document(tmp_path / "input.md", gnn_root=bad)
    assert not record["success"]
    assert "gnn_root" in record["error"]
    assert record["return_code"] == NEVER_STARTED
    assert not runner.run_lean_scripts(tmp_path / "empty", gnn_root=bad)
    assert dispatch == []


def test_installed_runner_needs_explicit_checkout_even_inside_source(
    tmp_path, monkeypatch, make_lean_checkout, dispatch, caplog
):
    source = make_lean_checkout(tmp_path / "project")
    monkeypatch.chdir(source)
    module = (
        tmp_path / "env/lib/python3.14/site-packages/gnn/execute/lean/lean_runner.py"
    )
    # A coincidental src directory near site-packages is not the runner's source.
    make_lean_checkout(module.parents[4])
    monkeypatch.setattr(runner, "__file__", str(module))
    inp = tmp_path / "inputs"
    inp.mkdir()
    doc = inp / "model.md"
    doc.write_text("## GNNSection\n")
    record = runner.verify_document(doc)
    assert not record["success"]
    assert "gnn_root" in record["error"]
    assert not runner.run_lean_scripts(inp)
    assert "gnn_root" in caplog.text
    assert not dispatch
    assert runner.verify_document(doc, gnn_root=source)["success"]
    assert dispatch == [(doc.resolve(), source.resolve(), 1800)]


def test_in_tree_runner_uses_module_checkout_without_an_override(
    tmp_path, monkeypatch, make_lean_checkout, dispatch
):
    source = make_lean_checkout(tmp_path / "source")
    module = source / "src/gnn/execute/lean/lean_runner.py"
    module.parent.mkdir(parents=True)
    module.touch()
    monkeypatch.setattr(runner, "__file__", str(module))
    monkeypatch.chdir(make_lean_checkout(tmp_path / "other"))
    target = tmp_path / "inputs"
    target.mkdir()
    document = target / "controller.md"
    document.write_text("## GNNSection\n")
    assert runner.verify_document(document)["success"]
    assert runner.run_lean_scripts(target, tmp_path / "reports")
    assert dispatch == [(document.resolve(), source.resolve(), 1800)] * 2
