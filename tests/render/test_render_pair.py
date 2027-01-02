"""Step 11 decisions for small two-state switches, without native execution."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from gnn.capabilities import kind_admission
from gnn.execute.metadata import _load_render_summary_contract
from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.pipeline.receipt_schemas import (
    VerifiedRenderPair,
    receipt_schema,
    render_config_sha256,
    verify_render_pair,
)
from gnn.render import find_render_artifact, process_render
from gnn.render.pomdp_contract import detect_pomdp_space_model_kinds

SUMMARY = "render_processing_summary.json"
VALIDATOR = Draft202012Validator(receipt_schema("render_processing_summary"))
FRAMEWORKS = ["bnlearn", "thrml"]
NOISY = "(0.8,0.2),(0.2,0.8)"
EXACT = "(1.0,0.0),(0.0,1.0)"
SHARED_STEMS = [
    pytest.param("switch", "switch", id="identical"),
    pytest.param("switch", "Switch", id="case"),
    pytest.param("sw\u00edtch", "swi\u0301tch", id="unicode"),
]
SWITCH = """## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
noisy

## ModelAnnotation
Two states and two observations, with one fixed action.

## StateSpaceBlock
A[2,2,type=float]
B[2,2,type=float]
C[2,type=float]
D[2,type=float]
s[2,1,type=float]
o[2,1,type=int]

## Connections
D>s
s-A
A-o
s-B

## InitialParameterization
A={(0.8,0.2),(0.2,0.8)}
B={(0.9,0.3),(0.1,0.7)}
C={(0.0,0.0)}
D={(0.6,0.4)}

## ModelParameters
num_hidden_states: 2
num_obs: 2
num_actions: 1
num_timesteps: 4
"""


def _write(path: Path, text: str = SWITCH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _read(output: Path) -> dict[str, Any]:
    summary = json.loads((output / SUMMARY).read_bytes())
    VALIDATOR.validate(summary)
    assert isinstance(summary, dict)
    return summary


def _expected(frameworks: list[str], **options: Any) -> str:
    # Independently bind the effective invocation, without trusting the receipt.
    config = {
        "frameworks": sorted(frameworks),
        "strict_validation": True,
        "strict_framework_success": True,
        "verbose": False,
        "pomdp_processing_available": True,
        "options": options,
    }
    expected = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    assert expected == render_config_sha256(config)
    return expected


def _verify(
    output: Path, source: Path, framework: str, **kwargs: Any
) -> VerifiedRenderPair:
    kwargs.setdefault("run_id", "switches")
    kwargs.setdefault("config_sha256", _expected(FRAMEWORKS))
    return verify_render_pair(output, source=source, framework=framework, **kwargs)


def _payload(script: Path) -> dict[str, Any]:
    # Inspect the public generated data without importing either backend.
    for node in ast.parse(script.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "PAYLOAD":
            assert isinstance(node.value, ast.Call)
            payload = json.loads(ast.literal_eval(node.value.args[0]))
            assert isinstance(payload, dict)
            return payload
    raise AssertionError("Missing generated payload")


@pytest.fixture
def mixed(tmp_path: Path) -> tuple[Path, Path, Path]:
    noisy = _write(tmp_path / "input" / "noisy.md")
    exact = _write(
        noisy.with_name("exact.md"),
        SWITCH.replace("noisy", "exact").replace(NOISY, EXACT),
    )
    output = tmp_path / "output"
    assert (
        process_render(noisy.parent, output, frameworks=FRAMEWORKS, run_id="switches")
        is True
    )
    return output, noisy, exact


def test_one_pair_in_either_order(mixed: tuple[Path, Path, Path]) -> None:
    output, noisy, exact = mixed
    for file in (noisy, exact):
        parsed = extract_pomdp_from_file(file, strict_validation=True)
        assert parsed is not None
        assert (parsed.num_states, parsed.num_observations, parsed.num_actions) == (
            2,
            2,
            1,
        )
        assert {kind.value for kind in detect_pomdp_space_model_kinds(parsed)} == {
            "flat"
        }
    assert all(kind_admission(name, "flat") is None for name in FRAMEWORKS)
    receipt = _read(output)
    assert receipt["total_framework_renderings"] == 4
    assert (
        receipt["successful_framework_renderings"]
        == receipt["total_framework_attempts"]
        == 3
    )
    assert receipt["unsupported_framework_count"] == 1
    assert receipt["failed_framework_renderings"] == []
    assert (receipt["framework_success_rate"], receipt["framework_coverage_rate"]) == (
        100,
        75,
    )
    message = receipt["unsupported_framework_renderings"][0]["message"]
    assert message.startswith("unsupported-thrml: structural-zero model/A")
    for first, second in ((noisy, exact), (exact, noisy)):
        receipt["file_results"] = {
            str(p): receipt["file_results"][str(p)] for p in (first, second)
        }
        _write(output / SUMMARY, json.dumps(receipt))
        refusal = _verify(output, exact, "thrml")
        assert (refusal.status, refusal.message, refusal.output_files) == (
            "unsupported",
            message,
            (),
        )
        for src, name in ((noisy, "bnlearn"), (noisy, "thrml"), (exact, "bnlearn")):
            pair = _verify(output, src, name)
            assert pair.status == "rendered"
            assert (pair.source, pair.framework, pair.run_id) == (src, name, "switches")
            assert pair.source_sha256 == hashlib.sha256(src.read_bytes()).hexdigest()
            (script,) = pair.output_files
            assert script.parent == output / src.stem / name
            data = _payload(script)
            params = data["components"][0]["parameters"] if name == "thrml" else data
            assert params["A"] == (
                [[1, 0], [0, 1]] if src == exact else [[0.8, 0.2], [0.2, 0.8]]
            )
            assert params["B"] == [[[0.9], [0.3]], [[0.1], [0.7]]]
            assert params["D"] == [0.6, 0.4]
        assert (
            find_render_artifact(output, "thrml", require_current=True)
            == _verify(output, noisy, "thrml").output_files[0]
        )


@pytest.mark.parametrize(
    ("before", "after", "matrix"),
    [
        ("(0.9,0.3),(0.1,0.7)", "(1.0,0.3),(0.0,0.7)", "B"),
        ("(0.6,0.4)", "(1.0,0.0)", "D"),
    ],
)
def test_other_structural_zeros(
    tmp_path: Path, before: str, after: str, matrix: str
) -> None:
    src = _write(tmp_path / "switch.md", SWITCH.replace(before, after))
    out = tmp_path / "render"
    assert (
        process_render(tmp_path, out, frameworks=FRAMEWORKS, run_id="switches") is True
    )
    _read(out)
    assert _verify(out, src, "bnlearn").status == "rendered"
    result = _verify(out, src, "thrml")
    assert result.status == "unsupported" and not result.output_files
    assert f"structural-zero model/{matrix}" in result.message


def test_failure_is_an_attempt(tmp_path: Path) -> None:
    src = _write(tmp_path / "switch.md", SWITCH.replace("0.9,0.3", "0.8,0.3"))
    out = tmp_path / "output"
    assert (
        process_render(tmp_path, out, frameworks=FRAMEWORKS, run_id="switches") is False
    )
    summary = _read(out)
    assert (
        summary["total_framework_attempts"]
        == len(summary["failed_framework_renderings"])
        == 2
    )
    for name in FRAMEWORKS:
        result = _verify(out, src, name)
        assert result.status == "failed" and not result.output_files
        assert "mass must be one" in result.message


@pytest.mark.parametrize("claimed_success", [True, False])
def test_file_outcome_must_agree_with_attempts(
    tmp_path: Path, claimed_success: bool
) -> None:
    first = _write(tmp_path / "one" / "good.md")
    failed = _write(first.with_name("bad.md"), SWITCH.replace("0.9,0.3", "0.8,0.3"))
    out = tmp_path / "render"
    frameworks = ["bnlearn"]
    config = _expected(frameworks)
    assert (
        process_render(first.parent, out, frameworks=frameworks, run_id="switches")
        is False
    )
    summary = _read(out)
    source, sibling = (failed, first) if claimed_success else (first, failed)
    row = summary["file_results"][str(source)]
    assert row["overall_success"] is not claimed_success
    # A recount alone cannot detect a false file verdict with matching totals.
    row["overall_success"] = claimed_success
    summary["successful_files"] = 2 if claimed_success else 0
    summary["failed_files"] = 0 if claimed_success else 2
    _write(out / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError, match="file disposition"):
        _verify(out, source, "bnlearn", config_sha256=config)

    fresh = _write(tmp_path / "two" / "fresh.md")
    assert process_render(fresh.parent, out, frameworks=frameworks, run_id="switches")
    assert set(_read(out)["file_results"]) == {str(sibling), str(fresh)}
    expected = "rendered" if claimed_success else "failed"
    assert _verify(out, sibling, "bnlearn", config_sha256=config).status == expected


def _numbered_step(source: Path, out: Path, *args: str, expected: int = 0) -> Path:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gnn.11_render",
            "--target-dir",
            str(source),
            "--output-dir",
            str(out),
            "--frameworks",
            *args,
        ],
        env={**os.environ, "GNN_RUN_ID": "switches"},
        cwd=out.parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == expected, result.stderr
    return out / "11_render_output"


def test_all_refused_and_empty_numbered_step(tmp_path: Path) -> None:
    src = _write(tmp_path / "input" / "switch.md", SWITCH.replace(NOISY, EXACT))
    for case, expected in (("refused", 0), ("empty", 2)):
        render = _numbered_step(
            src.parent,
            tmp_path / case,
            "thrml",
            "--strict-framework-success",
            expected=expected,
        )
        if case == "empty":
            assert not (render / SUMMARY).exists()
            continue
        summary = _read(render)
        assert (
            summary["successful_files"] == summary["unsupported_framework_count"] == 1
        )
        assert (
            summary["total_framework_attempts"]
            == summary["successful_framework_renderings"]
            == 0
        )
        assert (
            summary["framework_success_rate"] == summary["framework_coverage_rate"] == 0
        )
        digest = _expected(
            ["thrml"], recursive=True, timesteps=None, simulation_params={}
        )
        pair = _verify(render, src, "thrml", config_sha256=digest)
        assert pair.status == "unsupported" and pair.output_files == ()
        src.unlink()


@pytest.mark.parametrize(
    ("target", "key", "value"),
    [
        ("summary", "schema", "gnn.render_processing_summary/v2"),
        ("summary", "total_files", -1),
        ("summary", "framework_coverage_rate", 101),
        ("summary", "failed_framework_renderings", {}),
        ("summary", "file_results", []),
        ("identity", "run_id", "other"),
        ("identity", "config_sha256", "invalid"),
        ("options", "verbose", True),
        ("source", "handoff_refused", True),
        ("source", "error", "File could not be admitted"),
        ("source", "framework_results", {}),
        ("refusal", "unsupported", 1),
        ("refusal", "success", True),
        ("refusal", "status", "rendered"),
        ("refusal", "output_files", ["sibling.py"]),
        ("refusal", "message", ""),
    ],
)
def test_missing_or_inconsistent_proof(
    mixed: tuple[Path, Path, Path], target: str, key: str, value: Any
) -> None:
    output, _, exact = mixed
    summary = _read(output)
    row = summary["file_results"][str(exact)]
    parts = {
        "summary": summary,
        "identity": summary["receipt_identity"],
        "options": summary["configuration"],
        "source": row,
        "refusal": row["framework_results"]["thrml"],
    }
    parts[target][key] = value
    if target in {"summary", "refusal"} or key == "config_sha256":
        assert not VALIDATOR.is_valid(summary)
    _write(output / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError):
        _verify(output, exact, "thrml")


def test_current_source_even_for_refusals(mixed: tuple[Path, Path, Path]) -> None:
    output, noisy, exact = mixed
    for options in ({"run_id": "wrong"}, {"config_sha256": "0" * 64}):
        with pytest.raises(ValueError):
            _verify(output, exact, "thrml", **options)
    with pytest.raises(ValueError):
        _verify(output, noisy, "stan")
    with pytest.raises(ValueError):
        _verify(output, _write(noisy.parent / "other" / noisy.name), "thrml")
    _write(exact, SWITCH)
    with pytest.raises(ValueError):
        _verify(output, exact, "thrml")
    assert _verify(output, noisy, "thrml").status == "rendered"


@pytest.mark.parametrize("invalid", ["duplicate", "encoding"])
def test_unreadable_summary_cannot_carry(
    mixed: tuple[Path, Path, Path], invalid: str
) -> None:
    output, _, exact = mixed
    receipt = output / SUMMARY
    if invalid == "duplicate":
        # Normal JSON decoding would discard the first value.
        raw = receipt.read_text(encoding="utf-8")
        _write(receipt, raw.replace('"thrml": {', '"thrml": {}, "thrml": {'))
    else:
        receipt.write_bytes(b"\xff")
    with pytest.raises(ValueError):
        _verify(output, exact, "thrml")
    fresh = _write(output.parent / "two" / "fresh.md")
    assert process_render(
        fresh.parent, output, frameworks=FRAMEWORKS, run_id="switches"
    )
    assert set(_read(output)["file_results"]) == {str(fresh)}
    assert _verify(output, fresh, "thrml").status == "rendered"


def test_v1_receipt_rules_match_the_render_registry() -> None:
    """Check default membership and primary file types for every renderer."""
    from gnn.frameworks import RENDER_FRAMEWORKS
    from gnn.pipeline import _render_receipt as reader
    from gnn.render import framework_registry as registry

    assert tuple(registry.FRAMEWORK_REGISTRY) == RENDER_FRAMEWORKS
    assert reader._V1_DEFAULT_FRAMEWORKS == tuple(registry.get_default_frameworks())
    for name, spec in registry.FRAMEWORK_REGISTRY.items():
        suffix = spec["file_extension"]
        if name == "stan":
            assert suffix == ".stan"
            suffix = ".py"
        assert reader._v1_primary_suffix(name) == suffix, name


@pytest.mark.parametrize("preset", ["all", "lite"])
def test_presets_do_not_select_experimental_targets(
    tmp_path: Path, preset: str
) -> None:
    from gnn.render.framework_registry import (
        get_default_frameworks,
        get_lite_frameworks,
    )

    src = _write(tmp_path / "in" / "switch.md")
    out = _numbered_step(src.parent, tmp_path / "render", preset)
    names = get_default_frameworks() if preset == "all" else get_lite_frameworks()
    config = render_config_sha256(
        {
            "frameworks": "all" if preset == "all" else sorted(names),
            "strict_validation": True,
            "strict_framework_success": False,
            "verbose": False,
            "pomdp_processing_available": True,
            "options": {"recursive": True, "timesteps": None, "simulation_params": {}},
        }
    )
    assert set(_read(out)["file_results"][str(src)]["framework_results"]) == set(names)
    assert _verify(out, src, "pymdp", config_sha256=config).status == "rendered"
    for name in ("thrml", "cpomdp"):
        with pytest.raises(ValueError, match="not selected"):
            _verify(out, src, name, config_sha256=config)


def test_partial_file_keeps_each_outcome(tmp_path: Path) -> None:
    from gnn.pipeline.artifact_ownership import changed_artifacts, snapshot_files

    src = _write(
        tmp_path / "in" / "switch.md", SWITCH.replace("timesteps: 4", "timesteps: 0")
    )
    out = tmp_path / "render"
    selected = ["bnlearn", "stan"]
    before = snapshot_files(out)
    assert (
        process_render(src.parent, out, frameworks=selected, run_id="switches") is False
    )
    assert "render/" + SUMMARY in {
        item["path"] for item in changed_artifacts(out, tmp_path, before)
    }
    assert not _read(out)["file_results"][str(src)]["overall_success"]
    config = _expected(selected)
    assert _verify(out, src, "bnlearn", config_sha256=config).status == "failed"
    assert _verify(out, src, "stan", config_sha256=config).status == "rendered"
    second = _write(tmp_path / "two" / "fresh.md")
    assert process_render(second.parent, out, frameworks=selected, run_id="switches")
    assert _verify(out, src, "bnlearn", config_sha256=config).status == "failed"
    assert _verify(out, src, "stan", config_sha256=config).status == "rendered"


def test_recorded_pymdp_metadata_is_checked_even_if_preexisting(tmp_path: Path) -> None:
    from gnn.pipeline.artifact_ownership import changed_artifacts, snapshot_files

    src = _write(tmp_path / "in" / "switch.md")
    out = tmp_path / "render"
    config = _expected(["pymdp"])
    assert process_render(src.parent, out, frameworks=["pymdp"], run_id="switches")
    primary = _verify(out, src, "pymdp", config_sha256=config).output_files[0]
    metadata = _write(primary.with_suffix(".metadata.json"), '{"example":"switch"}')
    before = snapshot_files(out)
    assert process_render(src.parent, out, frameworks=["pymdp"], run_id="switches")
    assert _verify(out, src, "pymdp", config_sha256=config).output_files == (
        primary,
        metadata,
    )
    # Dispatch records any present sidecar. A byte match alone cannot date it.
    changed = changed_artifacts(out, tmp_path, before)
    assert all(tmp_path / item["path"] != metadata for item in changed)
    _write(metadata, "{}")
    with pytest.raises(ValueError):
        _verify(out, src, "pymdp", config_sha256=config)
    metadata.unlink()
    with pytest.raises(ValueError):
        _verify(out, src, "pymdp", config_sha256=config)


@pytest.mark.parametrize(
    "change",
    [
        "empty",
        "duplicate",
        "extra",
        "missing",
        "sibling",
        "claimed",
        "alias",
        "mismatch",
    ],
)
def test_reject_incomplete_or_shared_inventory(
    mixed: tuple[Path, Path, Path], change: str
) -> None:
    output, noisy, exact = mixed
    summary = _read(output)
    pair = summary["file_results"][str(noisy)]["framework_results"]["bnlearn"]
    sibling = summary["file_results"][str(exact)]["framework_results"]["bnlearn"]
    paths, ids = pair["output_files"], pair["artifact_identities"]
    if change == "empty":
        paths.clear()
        ids.clear()
    elif change == "duplicate":
        paths.extend(paths)
        ids.extend(ids)
    elif change == "extra":
        extra = _write(Path(paths[0]).with_name("extra.py"), "extra\n")
        paths.append(str(extra))
        ids.append(
            {
                "path": str(extra),
                "sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
            }
        )
    elif change == "missing":
        ids.clear()
    elif change == "sibling":
        pair.update(sibling)
    elif change == "claimed":
        sibling.update(pair)
    elif change == "alias":
        sibling["output_files"] = [
            str(Path(paths[0]).with_name(Path(paths[0]).name.upper()))
        ]
    else:
        ids[0]["sha256"] = "0" * 64
    _write(output / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError):
        _verify(output, noisy, "bnlearn")
    if change in ("sibling", "claimed", "alias"):
        fresh = _write(output.parent / "other" / "fresh.md")
        assert process_render(
            fresh.parent, output, frameworks=FRAMEWORKS, run_id="switches"
        )
        assert set(_read(output)["file_results"]) == {str(fresh)}


@pytest.mark.parametrize(
    "change", ["removed", "changed", "omitted", "symlink", "wrong-stem"]
)
def test_stan_requires_both_outputs(tmp_path: Path, change: str) -> None:
    src = _write(tmp_path / "src" / "switch.md")
    out = tmp_path / "render"
    assert process_render(src.parent, out, frameworks=["stan"], run_id="switches")
    config = _expected(["stan"])
    summary = _read(out)
    pair = summary["file_results"][str(src)]["framework_results"]["stan"]
    driver, program = map(Path, pair["output_files"])
    assert driver.suffix == ".py" and driver.with_suffix(".stan") == program
    pair["artifact_identities"].reverse()
    _write(out / SUMMARY, json.dumps(summary))
    assert _verify(out, src, "stan", config_sha256=config).output_files == (
        driver,
        program,
    )
    allowed, failed, refused = _load_render_summary_contract(
        out, ["stan"], logging.getLogger(), run_id="switches"
    )
    assert allowed == {driver} and failed == refused == []
    if change == "removed":
        program.unlink()
    elif change == "changed":
        _write(program, "different program\n")
    elif change == "omitted":
        pair["output_files"].pop()
        pair["artifact_identities"].pop(0)
        _write(out / SUMMARY, json.dumps(summary))
    else:
        different = program.rename(program.with_name("other.stan"))
        if change == "symlink":
            program.symlink_to(different)
        else:
            pair["output_files"][1] = str(different)
            pair["artifact_identities"][0]["path"] = str(different)
            _write(out / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError):
        _verify(out, src, "stan", config_sha256=config)


def test_pinned_inventory_and_legacy_readers(mixed: tuple[Path, Path, Path]) -> None:
    out, noisy, _ = mixed
    summary = _read(out)
    original = hashlib.sha256((out / SUMMARY).read_bytes()).hexdigest()
    result = _verify(out, noisy, "thrml", receipt_sha256=original)
    assert result.status == "rendered"
    before = _load_render_summary_contract(
        out, FRAMEWORKS, logging.getLogger(), run_id="switches"
    )
    summary["file_results"][str(noisy)]["framework_results"]["thrml"]["message"] = (
        "changed"
    )
    _write(out / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError, match="trusted"):
        _verify(out, noisy, "thrml", receipt_sha256=original)
    summary.pop("schema")
    assert not VALIDATOR.is_valid(summary)
    _write(out / SUMMARY, json.dumps(summary))
    assert (
        _load_render_summary_contract(
            out, FRAMEWORKS, logging.getLogger(), run_id="switches"
        )
        == before
    )
    assert (
        find_render_artifact(out, "thrml", require_current=True)
        == result.output_files[0]
    )
    with pytest.raises(ValueError):
        _verify(out, noisy, "thrml")
    (out / SUMMARY).unlink()
    with pytest.raises(ValueError):
        _verify(out, noisy, "thrml")


@pytest.mark.parametrize(
    "prior",
    [
        "current",
        "legacy",
        "future",
        "incomplete",
        "changed",
        "other-run",
        "missing-pair",
        "missing-overall",
        "wrong-totals",
        "handoff_refused",
        "validation_failed_strict",
        "error",
        "wrong-directory",
        "malformed-generated",
    ],
)
def test_only_current_complete_scopes_carry(tmp_path: Path, prior: str) -> None:
    first = _write(tmp_path / "one" / "first.md")
    second = _write(tmp_path / "two" / "second.md")
    out = tmp_path / "render"
    assert process_render(first.parent, out, frameworks=FRAMEWORKS, run_id="switches")
    summary = _read(out)
    if prior == "legacy":
        summary.pop("schema")
    elif prior == "future":
        summary["schema"] = "gnn.render_processing_summary/v2"
    elif prior == "incomplete":
        summary["file_results"][str(first)]["framework_results"]["bnlearn"][
            "artifact_identities"
        ] = []
    elif prior == "changed":
        summary["configuration"]["verbose"] = True
    elif prior == "missing-pair":
        summary["file_results"][str(first)]["framework_results"].pop("bnlearn")
    elif prior == "missing-overall":
        summary["file_results"][str(first)].pop("overall_success")
    elif prior == "wrong-totals":
        summary["successful_framework_renderings"] = 0
    elif prior == "wrong-directory":
        summary["file_results"][str(first)]["base_output_dir"] = str(out / "other")
    elif prior == "malformed-generated":
        summary["file_results"][str(first)]["generated_files"] = [1]
    elif prior in ("handoff_refused", "validation_failed_strict", "error"):
        summary["file_results"][str(first)][prior] = (
            "failed" if prior == "error" else True
        )
    _write(out / SUMMARY, json.dumps(summary))
    run = "other" if prior == "other-run" else "switches"
    assert process_render(second.parent, out, frameworks=FRAMEWORKS, run_id=run)
    combined = _read(out)
    assert (str(first) in combined["file_results"]) is (prior == "current")
    assert _verify(out, second, "bnlearn", run_id=run).status == "rendered"
    assert any(
        json.loads(p.read_bytes()) == summary for p in (out / "history").glob("*.json")
    )
    second.unlink()
    assert process_render(second.parent, out, frameworks=FRAMEWORKS, run_id=run) == 2
    assert str(second) not in _read(out)["file_results"]
    with pytest.raises(ValueError):
        _verify(out, second, "bnlearn", run_id=run)


@pytest.mark.parametrize("directory", [1, ""])
def test_invalid_refusal_directory_is_not_republished(
    mixed: tuple[Path, Path, Path], directory: object
) -> None:
    out, noisy, exact = mixed
    summary = _read(out)
    refusal = summary["file_results"][str(exact)]["framework_results"]["thrml"]
    refusal["output_directory"] = directory
    _write(out / SUMMARY, json.dumps(summary))
    fresh = _write(out.parent / "other" / "fresh.md")
    assert process_render(fresh.parent, out, frameworks=FRAMEWORKS, run_id="switches")
    assert set(_read(out)["file_results"]) == {str(fresh), str(noisy)}


@pytest.mark.parametrize(("stem_a", "stem_b"), SHARED_STEMS)
@pytest.mark.parametrize("first_a", [NOISY, EXACT])
@pytest.mark.parametrize("remove_last", [True, False])
def test_retry_cannot_clear_ambiguous_ownership(
    tmp_path: Path, first_a: str, remove_last: bool, stem_a: str, stem_b: str
) -> None:
    from gnn.pipeline.artifact_ownership import changed_artifacts, snapshot_files

    scope, out = tmp_path / "one", tmp_path / "out"
    control = _write(tmp_path / "other" / "stable.md")
    selected = ["bnlearn"]
    config = _expected(selected)
    pin = ""

    def render(folder: Path) -> bool | int:
        nonlocal pin
        before = snapshot_files(out)
        result = process_render(folder, out, frameworks=selected, run_id="switches")
        (pin,) = (
            a["sha256"]
            for a in changed_artifacts(out, tmp_path, before)
            if a["path"] == "out/" + SUMMARY
        )
        return result

    def check(src: Path) -> VerifiedRenderPair:
        return _verify(out, src, "bnlearn", config_sha256=config, receipt_sha256=pin)

    # Assign the two tables in actual discovery order, keeping ModelName fixed.
    _write(scope / "a" / f"{stem_a}.md")
    _write(scope / "b" / f"{stem_b}.md")
    first, last = scope.rglob("*.md")
    last_a = EXACT if first_a == NOISY else NOISY
    _write(first, SWITCH.replace(NOISY, first_a))
    _write(last, SWITCH.replace(NOISY, last_a))
    tables = {NOISY: [[0.8, 0.2], [0.2, 0.8]], EXACT: [[1, 0], [0, 1]]}
    assert render(control.parent) is True
    assert render(scope) is True
    joint = _read(out)["file_results"]
    assert list(joint) == [str(control), str(first), str(last)]
    first_script, last_script = (
        Path(joint[str(src)]["framework_results"]["bnlearn"]["output_files"][0])
        for src in (first, last)
    )
    # A case-sensitive volume can keep separate files. Portable ownership
    # must still give the same verdict on either filesystem.
    shared = first_script.samefile(last_script)
    assert _payload(first_script)["A"] == tables[last_a if shared else first_a]
    assert _payload(last_script)["A"] == tables[last_a]
    for src in (first, last):
        with pytest.raises(ValueError):
            check(src)
    assert check(control).status == "rendered"

    removed, survivor = (last, first) if remove_last else (first, last)
    removed.unlink()
    assert render(removed.parent) == 2
    with pytest.raises(ValueError):
        check(survivor)
    assert set(_read(out)["file_results"]) == {str(control)}
    assert check(control).status == "rendered"

    assert render(survivor.parent) is True
    (program,) = check(survivor).output_files
    assert _payload(program)["A"] == tables[first_a if remove_last else last_a]
    assert check(control).status == "rendered"


@pytest.mark.parametrize(("stem_a", "stem_b"), SHARED_STEMS)
def test_fresh_scope_replaces_same_stem_even_when_bytes_match(
    tmp_path: Path, stem_a: str, stem_b: str
) -> None:
    first = _write(tmp_path / "one" / f"{stem_a}.md")
    second = _write(tmp_path / "two" / f"{stem_b}.md")
    out = tmp_path / "render"
    for src in (first, second):
        assert process_render(
            src.parent, out, frameworks=["bnlearn"], run_id="switches"
        )
    assert set(_read(out)["file_results"]) == {str(second)}
    assert (
        _verify(out, second, "bnlearn", config_sha256=_expected(["bnlearn"])).status
        == "rendered"
    )
    with pytest.raises(ValueError):
        _verify(out, first, "bnlearn", config_sha256=_expected(["bnlearn"]))


@pytest.mark.parametrize("reserve_stem", [False, True])
def test_standalone_parser_stem_is_independent_of_render_scope(
    tmp_path: Path, reserve_stem: bool
) -> None:
    from gnn.processing.multi_format_processor import process_gnn_multi_format

    inputs, output = tmp_path / "in", tmp_path / "out"
    _write(inputs / "a" / "switch.md")
    exact = _write(inputs / "b" / "switch.md", SWITCH.replace(NOISY, EXACT))
    stem = "switch-" + hashlib.sha256(b"b/switch.md").hexdigest()[:12]
    if reserve_stem:
        _write(inputs / f"{stem}.md")
        stem += "-1"
    assert process_gnn_multi_format(
        inputs, output, logging.getLogger(), serialize_preset="minimal", file_workers=1
    )
    render = output / "11_render_output"
    assert process_render(
        exact.parent, render, frameworks=FRAMEWORKS, run_id="switches"
    )
    row = _read(render)["file_results"][str(exact)]
    assert row["parsed_input"]["artifact_stem"] == stem
    assert _verify(render, exact, "bnlearn").status == "rendered"
    assert _verify(render, exact, "thrml").status == "unsupported"
    fresh = _write(tmp_path / "other" / "fresh.md")
    assert process_render(
        fresh.parent, render, frameworks=FRAMEWORKS, run_id="switches"
    )
    assert _verify(render, exact, "thrml").status == "unsupported"
    summary = _read(render)
    parsed = summary["file_results"][str(exact)]["parsed_input"]
    parsed["artifact_stem"] = (
        "switch-" + hashlib.sha256(b"a/switch.md").hexdigest()[:12]
    )
    _write(render / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError):
        _verify(render, exact, "bnlearn")
    assert process_render(
        fresh.parent, render, frameworks=FRAMEWORKS, run_id="switches"
    )
    assert set(_read(render)["file_results"]) == {str(fresh)}


@pytest.mark.parametrize(
    "field",
    [
        "missing-schema",
        "schema",
        "run_id",
        "model_id",
        "source_path",
        "source_relative_path",
        "source_sha256",
        "parsed_model_sha256",
        "artifact_stem",
    ],
)
def test_malformed_prior_handoff_cannot_block_or_join_fresh_rows(
    tmp_path: Path, field: str
) -> None:
    from gnn.processing.multi_format_processor import process_gnn_multi_format

    source = _write(tmp_path / "one" / "switch.md")
    other = _write(source.with_name("other.md"))
    output = tmp_path / "out"
    assert process_gnn_multi_format(
        source.parent,
        output,
        logging.getLogger(),
        serialize_preset="minimal",
        file_workers=1,
    )
    render = output / "11_render_output"
    assert process_render(
        source.parent, render, frameworks=FRAMEWORKS, run_id="switches"
    )
    summary = _read(render)
    parsed = summary["file_results"][str(source)]["parsed_input"]
    if field == "missing-schema":
        parsed.pop("schema")
    else:
        parsed[field] = "different"
    _write(render / SUMMARY, json.dumps(summary))
    with pytest.raises(ValueError):
        _verify(render, source, "bnlearn")
    fresh = _write(tmp_path / "two" / "fresh.md")
    assert process_render(
        fresh.parent, render, frameworks=FRAMEWORKS, run_id="switches"
    )
    assert set(_read(render)["file_results"]) == {str(fresh), str(other)}
    for src in (fresh, other):
        assert _verify(render, src, "bnlearn").status == "rendered"


def test_staged_switches_and_refused_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn.pipeline.artifact_ownership import changed_artifacts, snapshot_files
    from gnn.pipeline.run_context import build_run_context
    from gnn.processing.multi_format_processor import process_gnn_multi_format

    inputs, output = tmp_path / "in", tmp_path / "out"
    noisy = _write(inputs / "a" / "switch.md")
    exact = _write(inputs / "b" / "switch.md", SWITCH.replace(NOISY, EXACT))
    ctx = build_run_context(
        inputs, output, "switches", [3, 11], {}, frameworks=FRAMEWORKS
    )
    monkeypatch.setenv("GNN_RUN_CONTEXT_FILE", str(ctx.write(output / "context.json")))
    monkeypatch.setenv("GNN_RUN_ID", ctx.run_id)
    assert process_gnn_multi_format(
        ctx.input_view(3),
        output,
        logging.getLogger(),
        serialize_preset="minimal",
        file_workers=1,
    )
    parsed, render = output / "3_gnn_output", output / "11_render_output"
    _write(
        output / "00_pipeline_summary" / "current_summary.json",
        json.dumps(
            {
                "run_id": ctx.run_id,
                "steps": [{"artifacts": changed_artifacts(parsed, output, {})}],
            }
        ),
    )
    view = ctx.input_view(11)
    assert process_render(view, render, frameworks=FRAMEWORKS)
    config = _expected(FRAMEWORKS, backend_options={})
    inventory = {
        item["path"]: item["sha256"] for item in changed_artifacts(render, output, {})
    }
    pin = inventory["11_render_output/" + SUMMARY]
    assert (
        _verify(render, noisy, "thrml", config_sha256=config, receipt_sha256=pin).status
        == "rendered"
    )
    assert _verify(render, exact, "thrml", config_sha256=config).status == "unsupported"
    # A missing governing manifest aborts before publication. The previous
    # pin still identifies the previous snapshot, with no new inventory entry.
    manifest = parsed / "gnn_processing_results.json"
    prior_manifest = manifest.read_bytes()
    before = snapshot_files(render)
    manifest.unlink()
    assert process_render(view, render, frameworks=FRAMEWORKS) is False
    assert changed_artifacts(render, output, before) == []
    assert (
        _verify(render, noisy, "thrml", config_sha256=config, receipt_sha256=pin).status
        == "rendered"
    )
    manifest.write_bytes(prior_manifest)
    receipt = _read(render)
    model = next(
        m for m in receipt["model_selection"] if m["source_path"] == str(noisy)
    )
    staged = view / (model["artifact_stem"] + noisy.suffix)
    row = receipt["file_results"][str(staged)]
    assert row["parsed_input"]["model_id"] == model["model_id"]
    assert row["parsed_input"]["artifact_stem"] != noisy.stem
    for data, key in (
        (receipt, "run_id"),
        (receipt, "parsed_model_schema"),
        (model, "model_id"),
        (model, "sha256"),
        (row, "source_path"),
        (row["parsed_input"], "run_id"),
        (row["parsed_input"], "artifact_stem"),
        (row["parsed_input"], "source_sha256"),
        (row["source_identity"], "path"),
    ):
        original = data[key]
        data[key] = noisy.stem if key == "artifact_stem" else "different"
        _write(render / SUMMARY, json.dumps(receipt))
        with pytest.raises(ValueError):
            _verify(render, noisy, "thrml", config_sha256=config)
        data[key] = original

    parsed_input = row.pop("parsed_input")
    _write(render / SUMMARY, json.dumps(receipt))
    with pytest.raises(ValueError):
        _verify(render, noisy, "thrml", config_sha256=config)
    row["parsed_input"] = parsed_input
    _write(render / SUMMARY, json.dumps(receipt))
    _write(staged, "changed")
    with pytest.raises(ValueError):
        _verify(render, noisy, "thrml", config_sha256=config)
    _write(staged, SWITCH)
    _write(parsed / staged.stem / f"{staged.stem}_parsed.json", "{}")
    assert process_render(view, render, frameworks=FRAMEWORKS) is False
    rejected = _read(render)["file_results"][str(staged)]
    assert rejected["handoff_refused"] and rejected["framework_results"] == {}
    with pytest.raises(ValueError):
        _verify(render, noisy, "thrml", config_sha256=config)


def test_ambiguous_standalone_stem_and_unresolved_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "models"
    first = _write(source / "one" / "switch.md")
    second = _write(source / "two" / "switch.md")
    out = tmp_path / "out"
    assert process_render(source, Path("out"), frameworks=FRAMEWORKS, run_id="switches")
    for file in (first, second):
        with pytest.raises(ValueError):
            _verify(out, file, "bnlearn")
    second.unlink()
    assert process_render(source, Path("out"), frameworks=FRAMEWORKS, run_id="switches")
    assert _verify(out, first, "bnlearn").status == "rendered"
    monkeypatch.chdir(source)
    with pytest.raises(ValueError):
        _verify(out, first, "bnlearn")


@pytest.mark.parametrize(
    "case",
    [
        "intact",
        "changed",
        "missing-message",
        "success",
        "handoff_refused",
        "validation_failed_strict",
        "error",
    ],
)
def test_file_only_basic_failures_carry_without_inventing_pairs(
    tmp_path: Path, case: str
) -> None:
    from gnn.render.processor import (
        _process_single_gnn_file_basic,
        _write_render_receipt,
    )

    src = _write(tmp_path / "one" / "switch.md")
    out = tmp_path / "out"
    _write(out / src.stem, "A file already occupies the output directory.")
    row = _process_single_gnn_file_basic(src, out, False)
    assert row["success"] is False and "framework_results" not in row
    config = dict(
        frameworks="all",
        strict_validation=True,
        strict_framework_success=False,
        verbose=False,
        pomdp_processing_available=False,
        options={},
    )
    if case == "missing-message":
        row.pop("message")
    if case == "success":
        row["success"] = True
    if case in ("handoff_refused", "validation_failed_strict"):
        row[case] = "yes"
    if case == "error":
        row["error"] = 1
    _write_render_receipt(
        out, src.parent, {str(src): row}, config, "switches", "Basic rendering"
    )
    if case == "changed":
        _write(src, SWITCH.replace(NOISY, EXACT))
    second = _write(tmp_path / "two" / "fresh.md")
    other = _process_single_gnn_file_basic(second, out, False)
    _write_render_receipt(
        out, second.parent, {str(second): other}, config, "switches", "Basic rendering"
    )
    summary = _read(out)
    assert (str(src) in summary["file_results"]) is (case == "intact")
    assert summary["failed_files"] == int(case == "intact")
    assert summary["total_framework_renderings"] == len(other["framework_results"])
    with pytest.raises(ValueError):
        _verify(out, src, "bnlearn", config_sha256=render_config_sha256(config))


def test_basic_diagnostics_do_not_turn_into_verified_outputs(tmp_path: Path) -> None:
    from gnn.render.processor import (
        _process_single_gnn_file_basic,
        _write_render_receipt,
    )

    src = _write(tmp_path / "input" / "switch.md")
    out = tmp_path / "render"
    config = dict(
        frameworks="all",
        strict_validation=True,
        strict_framework_success=False,
        verbose=False,
        pomdp_processing_available=False,
        options={},
    )
    record = _process_single_gnn_file_basic(src, out, False)
    assert record["success"] and record["generated_files"]
    _write_render_receipt(
        out, src.parent, {str(src): record}, config, "switches", "Basic rendering"
    )
    basic = _read(out)["file_results"][str(src)]["framework_results"]
    assert (
        basic["discopy"]["generated_files"]
        and not basic["discopy"]["artifact_identities"]
    )
    digest = render_config_sha256(config)
    with pytest.raises(ValueError):
        _verify(out, src, "discopy", config_sha256=digest)
    assert _verify(out, src, "bnlearn", config_sha256=digest).status == "unsupported"


def test_named_switch_tables_are_a_bnlearn_refusal(tmp_path: Path) -> None:
    import re

    def factors(block: str) -> str:
        return "".join(re.sub(r"\b([ABCDso])\b", rf"\1_f{i}", block) for i in range(2))

    head, body = SWITCH.split("## StateSpaceBlock")
    variables, body = body.split("## Connections")
    edges, body = body.split("## InitialParameterization")
    matrices, params = body.split("## ModelParameters")
    text = (
        f"{head}## StateSpaceBlock{factors(variables)}## Connections{factors(edges)}"
        f"## InitialParameterization{factors(matrices)}## ModelParameters{params}"
    )
    src = _write(tmp_path / "in" / "switch.md", text)
    out = tmp_path / "out"
    parsed = extract_pomdp_from_file(src, strict_validation=True)
    assert parsed is not None and parsed.matrices is not None
    assert {f"{key}_f{i}" for key in "ABCD" for i in range(2)} <= parsed.matrices.keys()
    assert process_render(src.parent, out, frameworks=["bnlearn"], run_id="switches")
    _read(out)
    pair = _verify(out, src, "bnlearn", config_sha256=_expected(["bnlearn"]))
    assert pair.status == "unsupported" and pair.output_files == ()
    assert (
        pair.message
        == "unsupported-bnlearn: component matrices require a verified joint mapping"
    )


def test_timed_switch_and_file_error(tmp_path: Path) -> None:
    from gnn.render.processor.parsing import timed_declarations

    def axis(name: str, role: str, offset: int = 0) -> dict[str, Any]:
        return dict(name=name, role=role, offset=offset, size=2)

    timed = {
        "storage": "first-axis-fastest",
        "profile": "switch",
        "state_order": ["s"],
        "action": "u",
        "choice": None,
        "outcome": "o",
        "domains": {"s": 2, "u": 2, "o": 2},
        "prior": {"s": ["0.6", "0.4"]},
        "trace": {"u": [0, 0], "o": [0, 1, 1]},
        "utility": [0, 0],
        "tables": {
            "move": {
                "axes": [axis("s", "latent", 1), axis("u", "action")],
                "cells": ["0.9", "0.1", "0.3", "0.7"],
            },
            "read": {
                "axes": [axis("o", "observed"), axis("s", "latent")],
                "cells": ["0.8", "0.2", "0.2", "0.8"],
            },
        },
    }
    header = SWITCH.split("## StateSpaceBlock")[0]
    model = (
        header + timed_declarations(timed) + "## TimedCategorical\n" + json.dumps(timed)
    )
    src = _write(tmp_path / "in" / "switch.md", model)
    out = tmp_path / "out"
    selected = ["rxinfer", "bnlearn"]
    assert process_render(src.parent, out, frameworks=selected, run_id="switches")
    _read(out)
    for name, status in (("rxinfer", "rendered"), ("bnlearn", "unsupported")):
        assert (
            _verify(out, src, name, config_sha256=_expected(selected)).status == status
        )
    # Timed models require at least one rendering for file success.
    refused = tmp_path / "refused"
    assert (
        process_render(src.parent, refused, frameworks=["bnlearn"], run_id="switches")
        is False
    )
    assert _read(refused)["unsupported_files"] == 1
    assert (
        _verify(refused, src, "bnlearn", config_sha256=_expected(["bnlearn"])).status
        == "unsupported"
    )
    _write(src, model.replace("s[2,type=int]", "s[3,type=int]"))
    assert (
        process_render(src.parent, out, frameworks=selected, run_id="switches") is False
    )
    assert "error" in _read(out)["file_results"][str(src)]
    with pytest.raises(ValueError):
        _verify(out, src, "rxinfer", config_sha256=_expected(selected))
