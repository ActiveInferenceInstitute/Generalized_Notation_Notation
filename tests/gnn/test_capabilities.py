"""The capability manifest agrees with the registries and the render gate.

``gnn.capabilities`` mirrors the parser/serializer inventory and derives
framework admission from the render declarations without importing either
stack. These tests pin the mirrors to the live registries and drive the real
Step 11 compatibility gate and renderers over the input corpus, so the
kind-level admission cannot drift from what GNN actually renders.
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

from gnn import capabilities as caps
from gnn.extract.model_kinds import ModelKind

REPO = Path(__file__).resolve().parents[2]
GNN_FILES = REPO / "input" / "gnn_files"
_NOT_MODELS = {"README.md", "INDEX.md", "AGENTS.md", "SPEC.md", "SKILL.md"}
_GATE_PREFIXES = (
    "unsupported-composition:",
    "unsupported-factored-continuous:",
    "unsupported-nonstationary:",
    "unsupported-continuous-state:",
    "structural-spec:",
    "unsupported-discrete-state:",
)


def test_format_mirrors_match_the_parsing_system() -> None:
    from gnn.parsers.common import FORMAT_EXTENSION_MAP
    from gnn.parsers.system import PARSER_REGISTRY, SERIALIZER_REGISTRY

    assert caps.PARSE_FORMATS == tuple(fmt.value for fmt in PARSER_REGISTRY)
    assert caps.SERIALIZE_FORMATS == tuple(fmt.value for fmt in SERIALIZER_REGISTRY)
    assert dict(caps.FORMAT_EXTENSIONS) == {
        extension: fmt.value for extension, fmt in FORMAT_EXTENSION_MAP.items()
    }


def test_document_is_deterministic_and_covers_every_inventory() -> None:
    from gnn.frameworks import ALL_FRAMEWORKS
    from gnn.render.framework_registry import FRAMEWORK_REGISTRY
    from gnn.schemas.extension_registry import registry_document

    document = caps.capabilities()
    assert json.dumps(document, sort_keys=True) == json.dumps(
        caps.capabilities(), sort_keys=True
    )
    assert document["schema"] == "gnn-capabilities/v1"
    assert list(document["frameworks"]) == list(FRAMEWORK_REGISTRY)
    assert document["framework_sets"]["execution_only"] == ["lean"]
    assert set(document["framework_sets"]["render"]) | {"lean"} == set(ALL_FRAMEWORKS)
    assert document["formats"]["parse_only"] == ["pnml"]
    assert document["model_kinds"]["values"] == [kind.value for kind in ModelKind]
    assert document["extension_sections"] == registry_document()
    contracts = document["contracts"]
    from gnn.model_record import model_record_schema

    assert contracts["model_record"] == "gnn-model-record/v1"
    assert contracts["model_record_schema_id"] == model_record_schema()["$id"]
    assert contracts["extraction"].startswith("1.")
    assert contracts["run_replay"] == "gnn.run_replay/v1"
    assert contracts["run_manifest_index"] == "3.2"
    assert set(contracts["receipt_schemas"]) == {
        "run_summary_identity",
        "run_manifest_index",
        "run_replay",
        "render_processing_summary",
    }
    from gnn.pipeline.receipt_schemas import receipt_schema

    assert (
        contracts["receipt_schemas"]["render_processing_summary"]
        == receipt_schema("render_processing_summary")["$id"]
    )
    for name, entry in document["frameworks"].items():
        assert entry["admitted_model_kinds"] == [
            kind.value for kind in ModelKind if caps.kind_admission(name, kind) is None
        ], name


def test_extraction_payload_reports_the_published_version() -> None:
    from gnn.extract.pomdp_extractor import extract_pomdp_from_file

    pomdp = extract_pomdp_from_file(
        GNN_FILES / "discrete" / "simple_mdp.md", strict_validation=True
    )
    assert pomdp is not None
    payload = pomdp.to_dict()
    assert (
        payload["extraction_schema_version"]
        == (caps.capabilities()["contracts"]["extraction"])
    )


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        (
            "flat",
            (
                "pymdp",
                "rxinfer",
                "activeinference_jl",
                "jax",
                "discopy",
                "pytorch",
                "numpyro",
                "stan",
                "bnlearn",
            ),
        ),
        (
            {ModelKind.CONTINUOUS},
            ("rxinfer", "jax", "pytorch", "numpyro", "stan", "ngclearn"),
        ),
        ("factored,continuous", ("jax",)),
        (["MULTI_AGENT", "continuous"], ("rxinfer", "jax")),
        ("nonstationary", ("pymdp",)),
        ("structural", ()),
        ("continuous,hybrid", ()),
        ("continuous,learning", ()),
    ],
)
def test_admissible_frameworks_without_experimental(
    kinds: Any, expected: tuple[str, ...]
) -> None:
    assert caps.admissible_frameworks(kinds, include_experimental=False) == expected


def test_experimental_and_kind_refusing_frameworks() -> None:
    assert caps.admissible_frameworks("continuous")[-2:] == ("cpomdp", "ngclearn")
    assert "thrml" in caps.admissible_frameworks("flat")
    assert "thrml" not in caps.admissible_frameworks("flat", include_experimental=False)
    assert "bnlearn" not in caps.admissible_frameworks("learning")
    assert caps.kind_admission("bnlearn", "learning") == (
        "unsupported-bnlearn: refuses model kinds ['learning']"
    )
    # A kind set without continuous is admitted exactly when every member is.
    assert caps.admissible_frameworks("factored,learning") == tuple(
        name
        for name in caps.admissible_frameworks("factored")
        if name in caps.admissible_frameworks("learning")
    )


@pytest.mark.parametrize("kinds", ["", "flat,unknown", [], "nope"])
def test_invalid_kind_sets_are_rejected(kinds: Any) -> None:
    with pytest.raises(ValueError):
        caps.admissible_frameworks(kinds)
    with pytest.raises(ValueError):
        caps.kind_admission("not-a-frame", "flat")


def _corpus() -> list[Path]:
    return [
        path for path in sorted(GNN_FILES.rglob("*.md")) if path.name not in _NOT_MODELS
    ]


def test_kind_admission_agrees_with_the_render_gate(tmp_path: Path) -> None:
    """Over the corpus: gate admission implies kind admission, and every kind
    refusal is a refusal of the gate or of the renderer itself."""
    from gnn.extract.pomdp_extractor import extract_pomdp_from_file
    from gnn.render.framework_registry import FRAMEWORK_REGISTRY
    from gnn.render.pomdp_contract import detect_pomdp_space_model_kinds
    from gnn.render.pomdp_processor import POMDPRenderProcessor, pomdp_to_gnn_spec
    from gnn.render.processor import render_gnn_spec

    processor = POMDPRenderProcessor(tmp_path / "gate")
    checked = renderer_refusals = 0
    for path in _corpus():
        pomdp = extract_pomdp_from_file(path, strict_validation=True)
        assert pomdp is not None, path
        kinds = detect_pomdp_space_model_kinds(pomdp)
        for frame in FRAMEWORK_REGISTRY:
            gate = processor._validate_pomdp_framework_compatibility(pomdp, frame)
            reason = caps.kind_admission(frame, kinds)
            checked += 1
            context = (path.name, frame, sorted(kind.value for kind in kinds))
            if reason is None:
                continue
            if reason.startswith(f"unsupported-{frame}:"):
                # Renderer-level refusal: the gate admits, the renderer refuses.
                success, message, files = render_gnn_spec(
                    pomdp_to_gnn_spec(pomdp),
                    frame,
                    tmp_path / f"{frame}_{path.stem}",
                )
                assert success is False and files == [], context
                assert (
                    f"unsupported-{frame}:" in message
                    or "unsupported-execution-contract:" in message
                ), (*context, message)
                renderer_refusals += 1
                continue
            assert gate["compatible"] is False, (*context, reason)
            gate_reason = str(gate["reason"])
            if not gate_reason.startswith("unsupported-execution-contract:"):
                assert gate_reason.startswith(reason.split(":")[0]), (
                    *context,
                    reason,
                    gate_reason,
                )
    assert checked == len(_corpus()) * len(FRAMEWORK_REGISTRY)
    assert renderer_refusals > 0
    assert all(prefix.endswith(":") for prefix in _GATE_PREFIXES)


def test_module_cli_prints_the_document_and_admission() -> None:
    out = io.StringIO()
    with redirect_stdout(out):
        code = caps.main(["--kinds", "factored,continuous", "--compact"])
    payload = json.loads(out.getvalue())
    assert code == 0
    assert payload["schema"] == "gnn-capabilities/v1"
    assert payload["admission"]["admissible"] == ["jax"]
    assert payload["admission"]["model_kinds"] == ["continuous", "factored"]
    assert set(payload["admission"]["refusals"]) == set(payload["frameworks"]) - {"jax"}

    out = io.StringIO()
    with redirect_stdout(out):
        code = caps.main(["--kinds", "flat,bogus"])
    payload = json.loads(out.getvalue())
    assert code == 1
    assert payload["error"]["code"] == "invalid_model_kinds"


def test_gnn_capabilities_json_envelope(capsys: pytest.CaptureFixture[str]) -> None:
    from gnn.cli import main

    assert main(["capabilities", "--json", "--kinds", "nonstationary"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "success"
    assert envelope["meta"]["command"] == "capabilities"
    assert envelope["data"]["schema"] == "gnn-capabilities/v1"
    assert envelope["data"]["admission"]["admissible"] == ["pymdp"]

    assert main(["capabilities", "--json", "--kinds", "bogus"]) == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "error"
    assert envelope["error"]["code"] == "invalid_model_kinds"
