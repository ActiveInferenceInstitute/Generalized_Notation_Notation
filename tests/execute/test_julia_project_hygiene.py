"""Julia project hygiene and model-family manifest pins.

Pins the Julia project contracts for the two executed Julia backends and the
continuous model-family row:

- Both ``Project.toml`` files parse as TOML, carry real project headers
  (``name`` + ``uuid``), and agree on a single Julia version floor
  (``julia = "1.10"``); the UUIDs must be freshly generated, never the
  former placeholder value.
- The four manifests carry a ``project_hash`` and agree with the runtime
  checked by each Julia workflow before it consumes the toolchain.
- The shipped ``input/model_family_manifest.json`` parses via
  ``load_model_family_manifest`` and the continuous family covers the
  ngc-learn LGSSM exemplar with the ``ngclearn`` backend listed.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import yaml

from gnn.pipeline.model_family_acceptance import load_model_family_manifest
from gnn.utils.runtime_safety.framework_availability import FRAMEWORK_JULIA_PACKAGES

REPO_ROOT = Path(__file__).resolve().parents[2]
RXINFER_PROJECT = REPO_ROOT / "src/gnn/execute/rxinfer/Project.toml"
RXINFER_MANIFEST = REPO_ROOT / "src/gnn/execute/rxinfer/Manifest.toml"
ACTIVEINFERENCE_PROJECT = REPO_ROOT / "src/gnn/execute/activeinference_jl/Project.toml"
ACTIVEINFERENCE_MANIFEST = (
    REPO_ROOT / "src/gnn/execute/activeinference_jl/Manifest.toml"
)
PLACEHOLDER_UUID = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"


def test_project_tomls_have_real_headers_and_one_julia_floor() -> None:
    rxinfer = tomllib.loads(RXINFER_PROJECT.read_text(encoding="utf-8"))
    activeinference = tomllib.loads(ACTIVEINFERENCE_PROJECT.read_text(encoding="utf-8"))

    for project, expected_name in (
        (rxinfer, "GnnRxInferModels"),
        (activeinference, "GnnActiveInferenceModels"),
    ):
        assert project["name"] == expected_name
        uuid = project["uuid"]
        assert uuid != PLACEHOLDER_UUID
        # Valid UUID shape: 8-4-4-4-12 hex segments.
        segments = uuid.split("-")
        assert [len(s) for s in segments] == [8, 4, 4, 4, 12]
        int(segments[0], 16)  # raises on non-hex placeholder-shaped values
        assert project["authors"] == ["GNN Pipeline"]
        assert project["version"] == "1.0.0"
        assert project["compat"]["julia"] == "1.10"

    assert rxinfer["compat"]["julia"] == activeinference["compat"]["julia"]


@pytest.mark.parametrize(
    ("workflow", "job", "log"),
    [
        ("rxinfer", "native-models", "rxinfer-native.log"),
        ("gridworld", "gridworld", "gridworld-julia.log"),
        ("render-acceptance", "render-acceptance", "toolchains.txt"),
    ],
)
def test_julia_workflow_matches_committed_manifests(
    workflow: str, job: str, log: str
) -> None:
    """Check even the weekly jobs when hosted native execution is unavailable."""
    path = REPO_ROOT / ".github/workflows" / f"{workflow}.yml"
    steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    (setup,) = [
        step
        for step in steps
        if step.get("uses", "").startswith("julia-actions/setup-julia@")
    ]
    version = setup["with"]["version"]
    for manifest_path in (
        RXINFER_MANIFEST,
        RXINFER_MANIFEST.parent / "inference/Manifest.toml",
        ACTIVEINFERENCE_MANIFEST,
        REPO_ROOT / "docs/rxinfer/multiagent_trajectory_planning/Manifest.toml",
    ):
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["manifest_format"] == "2.1"
        assert manifest.get("project_hash")
        assert manifest["julia_version"].startswith("1.13.")
        assert manifest["julia_version"] == version, manifest_path

    check = steps[steps.index(setup) + 1]
    assert check["env"]["JULIA_LOAD_PATH"] == "@stdlib"
    command = "julia --startup-file=no --history-file=no .github/check_julia_runtime.jl"
    assert any(
        line.startswith(command) and "| tee " in line and log in line
        for line in check["run"].splitlines()
    )
    assert "set -euo pipefail" in check["run"]
    assert "if" not in check
    assert not check.get("continue-on-error")
    assert any(
        step.get("uses", "").startswith("actions/upload-artifact@")
        and step.get("if") == "always()"
        and log in step["with"]["path"]
        for step in steps
    )
    for step in steps:
        if step.get("uses", "").startswith("julia-actions/cache@"):
            assert step["with"]["cache-name"] == f"gnn-julia-{version}"
    if workflow == "gridworld":
        # A first import during Step 12 can exhaust its 30-second probe.
        pipeline = next(
            i
            for i, step in enumerate(steps)
            if "src/gnn/main.py" in step.get("run", "")
        )
        for framework, packages in FRAMEWORK_JULIA_PACKAGES.items():
            assert any(
                f"--project=src/gnn/execute/{framework} " in line
                and f"using {', '.join(packages)}" in line
                for step in steps[:pipeline]
                for line in step.get("run", "").splitlines()
            ), framework


def test_continuous_family_lists_ngclearn_and_lgssm_exemplar() -> None:
    families = load_model_family_manifest(Path("input/model_family_manifest.json"))
    continuous = {family.name: family for family in families}["continuous"]

    assert continuous.frameworks is not None
    assert "ngclearn" in continuous.frameworks.split(",")
    assert "ngclearn_lgssm.md" in continuous.representative_files
    assert (REPO_ROOT / "input/gnn_files/continuous/ngclearn_lgssm.md").is_file()


def test_installed_rxinfer_checks_use_a_local_copy_of_the_standalone_rule() -> None:
    project = RXINFER_PROJECT.parent
    rule = project / "HalfspaceNode.jl"
    owner = REPO_ROOT / "docs/rxinfer/multiagent_trajectory_planning/HalfspaceNode.jl"
    assert rule.is_file() and not rule.is_symlink()
    assert rule.read_bytes() == owner.read_bytes()
    assert "../" not in (project / "test_models.jl").read_text(encoding="utf-8")
    includes = [
        line.strip()
        for line in (project / "test_models.jl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip().startswith("include(")
    ]
    assert includes == ['include(joinpath(@__DIR__, "HalfspaceNode.jl"))']


def test_inference_profile_preserves_model_and_exact_dependency_closure() -> None:
    """Keep the default plotting project and all shared package identities intact."""
    root = RXINFER_PROJECT.parent
    inference = root / "inference"
    full = tomllib.loads(RXINFER_PROJECT.read_text(encoding="utf-8"))
    reduced = tomllib.loads((inference / "Project.toml").read_text(encoding="utf-8"))
    assert "Plots" in full["deps"]
    assert reduced == {
        **full,
        "deps": {k: v for k, v in full["deps"].items() if k != "Plots"},
    }
    manifest = tomllib.loads(RXINFER_MANIFEST.read_text(encoding="utf-8"))
    lock = tomllib.loads((inference / "Manifest.toml").read_text(encoding="utf-8"))
    assert lock["manifest_format"] == manifest["manifest_format"]
    assert lock["julia_version"] == manifest["julia_version"]
    assert lock["project_hash"] and lock["project_hash"] != manifest["project_hash"]

    # Follow strong dependency edges in the full manifest from every remaining
    # direct root. Weak dependencies need not appear in the reduced graph.
    expected = {full["name"]}
    pending = list(reduced["deps"])
    while pending:
        name = pending.pop()
        if name not in expected:
            expected.add(name)
            (entry,) = manifest["deps"][name]
            pending.extend(entry.get("deps", []))
    assert set(lock["deps"]) == expected
    assert not expected.intersection({"Plots", "GR", "GR_jll", "FFMPEG_jll"})
    assert not any(name.startswith("Qt6") for name in expected)
    for name in expected:
        (actual,) = lock["deps"][name]
        (original,) = manifest["deps"][name]
        for key in ("uuid", "git-tree-sha1", "version", "path"):
            assert original.get(key) == actual.get(key), (name, key)
        deps = reduced["deps"] if name == full["name"] else original.get("deps", [])
        assert set(actual.get("deps", [])) == set(deps), name
    loader = inference / "src" / "GnnRxInferModels.jl"
    assert not loader.is_symlink()
    assert loader.read_text(encoding="utf-8").strip() == (
        'Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "src", "GnnRxInferModels.jl"))'
    )
