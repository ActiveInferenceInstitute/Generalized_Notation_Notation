"""Five timed categorical models and an opt-in native numerical replay.

From the checkout, run
    .venv/bin/python tests/render/test_timed_rxinfer.py --project JULIA_PROJECT --out DIRECTORY

Use the committed Julia project with RxInfer 6.4.0, JSON and Distributions installed.
The frozen fractions come from independent exhaustive path sums, cross-checked
against rational forward/backward messages. No renderer generated the answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from gnn.render.processor.parsing import timed_declarations
from gnn.render.rxinfer.rxinfer_renderer import RxInferRenderer
from gnn.render.timed_categorical import lower_timed_model

FIXTURES = Path(__file__).with_name("fixtures") / "timed"
CASES = json.loads((FIXTURES.parent / "timed-expected.json").read_text(encoding="utf8"))
SCHEMA = "gnn_timed_categorical_v1"
MODE = "exact sum-product on a joint categorical chain"
TOL = 1e-11


def fixture(name):
    path = FIXTURES / f"{name}.md"
    header, text = path.read_text(encoding="utf8").split("## TimedCategorical\n")
    data = json.loads(text)
    dims = data["domains"]
    fields = dict(
        action="u",
        outcome="r" if "r" in dims else "z",
        choice="q" if "q" in dims else None,
        state_order=["x", "y"],
    )
    original = dict(data)
    for key, value in fields.items():
        assert original.pop(key) == value
    canonical = json.dumps(original, sort_keys=True, indent=2) + "\n"
    assert hashlib.sha256(canonical.encode()).hexdigest() == CASES[name]["sha256"]
    return path, header + "## TimedCategorical\n", data


def columns(table):
    shape = [axis["size"] for axis in table["axes"]]
    return np.array(table["cells"], dtype=object).reshape(shape, order="F")


def variants(model):
    """Change model data only. Use clock shifts only for unique trace symbols."""
    yield "correct", model
    name = model["profile"]
    if name == "action-only":
        return
    history = model["trace"][model["outcome"]]
    for label, t, source in (
        ("feedback-early", 1, 2),
        ("feedback-late", 1, 0),
        ("stale-forecast", -1, -2),
    ):
        if history.count(history[t]) != 1:
            continue
        other = deepcopy(model)
        table = other["tables"]["By"]
        cells = columns(table)
        cells[:, :, history[t]] = cells[:, :, history[source]]
        table["cells"] = cells.flatten(order="F").tolist()
        yield label, other
    if model["domains"][model["outcome"]] == model["domains"]["u"]:
        other = deepcopy(model)
        other["tables"]["By"]["axes"][2] = other["tables"]["Bx"]["axes"][2].copy()
        yield "feedback-as-action", other
    if name in ("cross-4", "choice-3"):
        key, index, label = ("By", 1, "x-y") if name == "cross-4" else ("A", 2, "q-y")
        other = deepcopy(model)
        table = other["tables"][key]
        table["cells"] = columns(table).swapaxes(index, 3).flatten(order="F").tolist()
        yield label + "-payload-swap", deepcopy(other)
        axes = table["axes"]
        axes[index], axes[3] = axes[3], axes[index]
        yield "relabelled", other


def render_cases(folder, name):
    path, _, model = fixture(name)
    for kind, case in variants(model):
        key = f"{name}-{kind}"
        source = path
        if kind != "correct":
            source = folder / f"{key}.md"
            source.write_text(
                "## GNNSection\n\nActInfPOMDP\n\n## GNNVersionAndFlags\n\nGNN v1\n\n## ModelName\n\n"
                + key
                + "\n\n"
                + timed_declarations(case)
                + "## TimedCategorical\n"
                + json.dumps(case)
                + "\n",
                encoding="utf8",
            )
        output = folder / f"{key}.jl"
        success, error = RxInferRenderer().render_file(source, output)
        assert success, (key, error)
        program = output.read_text(encoding="utf8")
        assert "DiscreteTransition" in program and "infer(" in program
        yield output, kind, case


@pytest.mark.parametrize("name", sorted(CASES))
def test_render_timed_programs(tmp_path, name):
    rendered = list(render_cases(tmp_path, name))
    assert (
        len(rendered)
        == {
            "action-only": 1,
            "choice-3": 7,
            "cross-4": 7,
            "feedback-3": 3,
            "feedback-4": 5,
        }[name]
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_timed_filtering_and_feedback(name):
    """Check each observed prefix against the exact path sums without Julia."""
    _, _, model = fixture(name)
    for kind, case in variants(model):
        trace = lower_timed_model(case)
        mass = np.array(trace["prior"])
        for t, symbol in enumerate(trace["observed"]):
            if t:
                mass = np.array(trace["steps"][t - 1]) @ mass
            mass *= np.array(trace["sensors"][t])[symbol.index(1.0)]
            if kind in ("correct", "relabelled"):
                exact = CASES[name]["reference"]
                assert list(
                    compare(float(mass.sum()), exact["prefix"][t], f"{name}/{t}")
                )
                assert list(
                    compare(
                        (mass / mass.sum()).tolist(),
                        exact["filtered"][t],
                        f"{name}/{t}",
                    )
                )
        if kind in CASES[name]["controls"]:
            witness = CASES[name]["controls"][kind]
            assert list(compare(float(mass.sum()), witness["likelihood"], kind))
            assert list(
                compare((mass / mass.sum()).tolist(), witness["last_joint"], kind)
            )


@pytest.mark.parametrize(
    "shift, control", [(-1, "previous-choice"), (1, "next-choice")]
)
def test_choice_time_shift_is_observable(shift: int, control: str) -> None:
    """Retain current choice evidence. Only the outcome reads the wrong clock."""
    model = fixture("choice-3")[2]
    lowered = lower_timed_model(model)
    choices = model["trace"]["q"]
    mass = np.array(lowered["prior"])
    for t, r in enumerate(model["trace"]["r"]):
        if t:
            mass = np.array(lowered["steps"][t - 1]) @ mass
        q = choices[t]
        other = choices[t + shift] if 0 <= t + shift < len(choices) else q
        mass *= np.array(lowered["choice"][q]) * lowered["laws"][other][r]
    expected = CASES["choice-3"]["controls"][control]
    assert list(compare(float(mass.sum()), expected["likelihood"], control))
    assert list(compare((mass / mass.sum()).tolist(), expected["last_joint"], control))
    assert float(Fraction(expected["joint_tv_by_time"][-1])) > TOL


def compare(actual, expected, path):
    """Count every number, reject missing or extra dimensions, and bound absolute error."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for key, value in expected.items():
            yield from compare(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (value, target) in enumerate(zip(actual, expected, strict=True)):
            yield from compare(value, target, f"{path}/{i}")
    else:
        assert type(actual) in (int, float) and math.isfinite(actual), path
        error = abs(actual - float(Fraction(expected)))
        assert error <= TOL, (path, actual, expected, error)
        yield error, path


def check_metadata(model, actual, versions):
    meta = dict(
        schema=SCHEMA,
        inference=MODE,
        state_order=model["state_order"],
        axes={key: value["axes"] for key, value in model["tables"].items()},
        **versions,
    )
    assert actual.keys() == meta.keys() | {
        "filtered",
        "smoothed_joint",
        "prefix",
        "likelihood",
        "prospective",
    }
    for field, value in meta.items():
        assert json.dumps(actual[field], sort_keys=True) == json.dumps(
            value, sort_keys=True
        ), (model["profile"], field)


def verify(model, kind, actual, base, versions):
    name = model["profile"]
    answer = CASES[name]
    check_metadata(model, actual, versions)
    if kind in ("correct", "relabelled"):
        expected = answer["reference"]
        selected = {key: actual[key] for key in expected}
    else:
        target = answer["controls"][kind]
        series = actual["smoothed_joint"]
        tv = [
            sum(abs(a - b) for a, b in zip(s, t, strict=True)) / 2
            for s, t in zip(series, base["smoothed_joint"], strict=True)
        ]
        policy = actual["prospective"][target["witness_policy"]]
        selected = dict(
            likelihood=actual["likelihood"],
            last_joint=series[-1],
            joint_tv_by_time=tv,
            wrong_score=policy.get("intervene", policy)["utility"],
        )
        expected = {key: target[key] for key in selected}
        assert (
            abs(selected["wrong_score"] - float(Fraction(target["correct_score"])))
            > TOL
        )
    return list(compare(selected, expected, f"{name}/{kind}"))


# Run the emitted files unmodified, each with a fresh global namespace.
RUN = """
using RxInfer, JSON
rxinfer_version = pkgversion(RxInfer)
rxinfer_version == v"6.4.0" || error("Expected RxInfer 6.4.0, found $rxinfer_version")
versions = (julia=string(VERSION), rxinfer=string(rxinfer_version))
write("versions.json", JSON.json(versions))
for source in ARGS
    open(source * ".json", "w") do out
        redirect_stdout(out) do
            Base.include(Module(gensym(:Trial)), source)
        end
    end
end
"""


def check_boundary(name, actual):
    """Use relative tolerances. A rounded zero is a large error for tiny masses."""
    if name == "rare-2":
        prefix = [1.5e-13, 2.5e-26]
        filtered = [[1 / 3, 2 / 3], [1 / 5, 4 / 5]]
        outcome = [1.8e-13, 1 - 1.8e-13]
        utility = outcome[1]
    else:
        assert name == "reward-2"
        prefix = [0.5, 0.5]
        filtered = [[1, 0], [1, 0]]
        outcome, utility = [1, 0], 0
    assert actual["prospective"].keys() == {"0"}
    prediction = actual["prospective"]["0"]
    assert prediction.keys() == {"outcome", "utility"}
    for observed, exact in (
        (actual["prefix"], prefix),
        (actual["likelihood"], prefix[-1]),
        (actual["filtered"], filtered),
        (actual["smoothed_joint"], [filtered[-1]] * 2),
        (prediction["outcome"], outcome),
        (prediction["utility"], utility),
    ):
        assert np.shape(observed) == np.shape(exact)
        assert np.asarray(observed).dtype.kind in "iuf"
        np.testing.assert_allclose(observed, exact, rtol=1e-9, atol=0)


def replay_boundary(command, folder, versions, name, diagnostic):
    """Require the exact law or the documented numerical refusal."""
    path = FIXTURES.parent / f"{name}.md"
    output = folder / f"{name}.jl"
    success, error = RxInferRenderer().render_file(path, output)
    assert success, error
    result = subprocess.run(
        [*command, str(output.resolve())], cwd=folder, capture_output=True, text=True
    )
    output.with_suffix(".stderr").write_text(result.stderr, encoding="utf8")
    output.with_suffix(".stdout").write_text(result.stdout, encoding="utf8")
    if result.returncode:
        assert not result.stdout.strip()
        assert any(
            line.endswith(f"Timed categorical numerical disagreement: {diagnostic}")
            for line in result.stderr.splitlines()
        ), result.stderr
        return "rejected"
    model = json.loads(
        path.read_text(encoding="utf8").split("## TimedCategorical\n")[1]
    )
    actual = json.loads(result.stdout)
    check_metadata(model, actual, versions)
    check_boundary(name, actual)
    return "resolved"


def replay(project, folder, julia):
    folder.mkdir(parents=True, exist_ok=False)
    programs = [case for name in sorted(CASES) for case in render_cases(folder, name)]
    command = [
        julia,
        "--startup-file=no",
        "--history-file=no",
        f"--project={project.resolve()}",
    ]
    subprocess.run(
        [*command, "-e", RUN, *[str(p.resolve()) for p, _, _ in programs]],
        cwd=folder,
        check=True,
    )
    versions = json.loads((folder / "versions.json").read_text(encoding="utf8"))
    rare = replay_boundary(command, folder, versions, "rare-2", "likelihood at 1")
    reward = replay_boundary(
        command, folder, versions, "reward-2", "utility for intervention"
    )
    clean = {}
    errors = []
    for file, kind, model in programs:
        actual = json.loads(file.with_suffix(".jl.json").read_text(encoding="utf8"))
        if kind == "correct":
            clean[model["profile"]] = actual
        errors.extend(verify(model, kind, actual, clean[model["profile"]], versions))
    worst, path = max(errors)
    print(
        json.dumps(
            dict(
                programs=len(programs),
                rare=rare,
                reward=reward,
                **versions,
                comparisons=len(errors),
                maximum_error=worst,
                worst_field=path,
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--julia", default="julia")
    args = cli.parse_args()
    replay(args.project, args.out, args.julia)
