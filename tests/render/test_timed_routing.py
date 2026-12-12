"""Public rendering surfaces must preserve named time axes or refuse the model."""

import hashlib
import json
from pathlib import Path

import pytest

from gnn import parse_gnn_file
from gnn.frameworks import RENDER_FRAMEWORKS
from gnn.render.execution_contracts import refusal_class
from gnn.render.processor import process_render, render_gnn_spec
from gnn.render.processor.parsing import read_timed_spec
from gnn.render.rxinfer.rxinfer_renderer import RxInferRenderer, render_gnn_to_rxinfer

FIXTURES = Path(__file__).with_name("fixtures") / "timed"
SOURCE = FIXTURES / "choice-3.md"


def test_public_summary_and_step11_render_identically(tmp_path: Path) -> None:
    """The published CLI route must not take the ordinary flat composition path."""
    assert process_render(FIXTURES, tmp_path, frameworks=["rxinfer", "jax"])
    summary = json.loads((tmp_path / "render_processing_summary.json").read_text())
    assert summary["successful_framework_renderings"] == 5
    assert summary["unsupported_framework_count"] == 5
    assert summary["failed_files"] == 0
    for path, result in summary["file_results"].items():
        source = Path(path)
        ok, _, outputs = render_gnn_spec(
            parse_gnn_file(source), "rxinfer", tmp_path / "direct"
        )
        assert ok and len(outputs) == 1
        receipt = result["framework_results"]["rxinfer"]
        script = Path(outputs[0]).read_bytes()
        assert Path(receipt["output_files"][0]).read_bytes() == script
        assert (
            receipt["artifact_identities"][0]["sha256"]
            == hashlib.sha256(script).hexdigest()
        )
        assert result["framework_results"]["jax"]["status"] == "unsupported"


@pytest.mark.parametrize("target", sorted(set(RENDER_FRAMEWORKS) - {"rxinfer"}))
def test_unsupported_backends_never_flatten(target: str, tmp_path: Path) -> None:
    ok, reason, outputs = render_gnn_spec(parse_gnn_file(SOURCE), target, tmp_path)
    assert not ok and refusal_class(reason) == "timed-categorical"
    assert not outputs and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("label", "change"),
    [
        ("q[3,type=int]", "q[4,type=int]"),
        ("q>r", "y>r"),
        ('"action": "u"', '"action":"u","action":"u"'),
        ('"role": "action"', '"role":"observed"'),
        ('"offset": 1', '"offset": 0'),
        ('"role": "action",', ""),
        ("## ModelName", "## ModelName\nA\n## ModelName"),
        ("## GNNSection", "## InitialParameterization\nA=[1]\n## GNNSection"),
        ("GNN v1", "GNN v2"),
        ("## GNNSection", "preamble\n## GNNSection"),
        ("## ModelName", "## ModelName\n  ## InitialParameterization"),
        ("## ModelName", "## ModelName\n  ## TimedCategorical"),
    ],
)
def test_malformed_trace_never_writes_program(
    label: str, change: str, tmp_path: Path
) -> None:
    text = SOURCE.read_text()
    assert label in text
    path = tmp_path / "bad.md"
    path.write_text(text.replace(label, change, 1))
    output = tmp_path / "bad.jl"
    ok, reason = RxInferRenderer().render_file(path, output)
    assert not ok and reason
    assert not output.exists()


def test_mixed_and_simulated_specs_are_refused(tmp_path: Path) -> None:
    spec = read_timed_spec(SOURCE)
    assert spec is not None
    output = tmp_path / "script.jl"
    ok, why, _ = render_gnn_to_rxinfer(
        {**spec, "initialparameterization": {"D": [1]}}, output
    )
    assert not ok and refusal_class(why) == "composition"
    ok, why, _ = render_gnn_to_rxinfer(spec, output, {"inference_mode": "online"})
    assert not ok and "options" in why
    assert not output.exists()


def test_source_labels_are_data(tmp_path: Path) -> None:
    spec = read_timed_spec(SOURCE)
    assert spec is not None
    tables = spec["timed_categorical"]["tables"]
    label = "$(missing_variable)"
    tables[label] = tables.pop("A")
    output = tmp_path / "script.jl"
    ok, _, _ = render_gnn_to_rxinfer(spec, output)
    assert ok and label not in output.read_text()


def test_cli_timed_refusals_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same explicit sources validate and report the refusal in JSON."""
    from gnn import cli

    for model in sorted(FIXTURES.glob("*.md")):
        assert (
            cli.main(["validate", str(model), "--strict", "--json"]) == cli.EXIT_SUCCESS
        )
        assert json.loads(capsys.readouterr().out)["status"] == "success"
    for framework in ("rxinfer", "jax"):
        output = tmp_path / f"{framework}.jl"
        code = cli.main(
            [
                "render",
                str(SOURCE),
                "--framework",
                framework,
                "--json",
                "--output",
                str(output),
            ]
        )
        envelope = json.loads(capsys.readouterr().out)
        if framework == "rxinfer":
            assert code == cli.EXIT_SUCCESS and envelope["status"] == "success"
            assert (
                output.read_bytes() == Path(envelope["data"]["artifact"]).read_bytes()
            )
        else:
            assert code == cli.EXIT_ERROR and not output.exists()
            assert refusal_class(envelope["error"]["message"]) == "timed-categorical"


def test_singleton_latent_is_valid_but_unsupported_by_rxinfer(tmp_path: Path) -> None:
    """A degenerate one-state joint chain fails in native DiscreteTransition."""
    from gnn.render.timed_categorical import lower_timed_model

    spec = read_timed_spec(FIXTURES.parent / "rare-2.md")
    assert spec
    model = spec["timed_categorical"]
    model["domains"]["x"] = 1
    model["prior"]["x"] = [1]
    for table in model["tables"].values():
        for axis in table["axes"]:
            if axis["name"] == "x":
                axis["size"] = 1
        table["cells"] = [1] if table["axes"][0]["name"] == "x" else ["1/2", "1/2"]
    assert lower_timed_model(model)["prior"] == [1.0]
    output = tmp_path / "one.jl"
    ok, reason, _ = render_gnn_to_rxinfer(spec, output)
    assert not ok and refusal_class(reason) == "timed-categorical"
    assert not output.exists()
