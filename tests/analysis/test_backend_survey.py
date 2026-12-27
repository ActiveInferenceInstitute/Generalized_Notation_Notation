"""Independent numerical and provenance checks for model-by-backend surveys."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn.analysis.filter_energy import (
    categorical_energy,
    filter_energy,
    gaussian_energy,
)
from gnn.analysis.finite_energy import observed_vfe, one_step_efe_components
from gnn.analysis.survey import (
    EXECUTION,
    RENDER,
    TYPES,
    VALIDATION,
    survey,
    trace_metrics,
)
from gnn.analysis.survey_report import write_survey
from gnn.cli import main


def trial() -> dict[str, Any]:
    return dict(
        beliefs=[[0.8, 0.2], [0.45, 0.55]],
        observations=[0, 1],
        actions=[1, 0],
        num_timesteps=2,
        filter_inputs=dict(
            A=[[0.8, 0.2], [0.2, 0.8]],
            D=[0.5, 0.5],
            B=[[[1, 0.1], [0, 0.6]], [[0, 0.9], [1, 0.4]]],
            preference_logits=[-1.0, 0.5],
        ),
    )


def test_conditional_costs_and_alternatives() -> None:
    d = trial()
    m = d["filter_inputs"]
    r = categorical_energy(d)
    assert r["vfe"][0] == pytest.approx(math.log(2))
    assert r["posterior_kl_gap"][0] == pytest.approx(0)
    assert r["posterior_kl_gap"][1] > 0
    # The previous action picked slice one, so the prior is (.2, .8).
    assert r["vfe"][1] == pytest.approx(
        observed_vfe(1, [0.45, 0.55], [0.2, 0.8], m["A"])
    )
    for t, q in enumerate(d["beliefs"]):
        for u in range(2):
            e = one_step_efe_components(
                q, m["A"], m["B"], u, preference_logits=m["preference_logits"]
            )
            assert r["efe_by_action"][t][u] == pytest.approx(e.total)
            assert r["information_gain"][t][u] == pytest.approx(e.mutual_information)
    assert r["efe_by_action"][0][0] != r["efe_by_action"][0][1]
    d["inference_contract"] = "bnlearn_fixed_action_filter_v1"
    d["parameters"] = {k: m[k] for k in ("A", "B", "D")}
    d["transition_actions"] = [1]
    d.pop("actions")
    fixed = categorical_energy(d)
    assert fixed["vfe"] == r["vfe"] and "efe_by_action" not in fixed


def test_schedule_passive_and_static() -> None:
    d = trial()
    expected = categorical_energy(d)["vfe"]
    m = d["filter_inputs"]
    b = m.pop("B")
    m["B_schedule"] = [b]
    assert categorical_energy(d)["vfe"] == expected
    m["B_schedule"] = []
    with pytest.raises(ValueError, match="B_schedule"):
        categorical_energy(d)
    m.pop("B_schedule")
    m.pop("preference_logits")
    m["B"] = np.asarray(b)[:, :, 1:]
    d.update(actions=[], control_mode="none")
    assert categorical_energy(d)["vfe"] == expected
    d.update(beliefs=[[0.8, 0.2]], observations=[0], num_timesteps=1)
    m.pop("B")
    assert categorical_energy(d)["vfe"] == expected[:1]


@pytest.mark.parametrize(
    "key,value",
    [
        ("actions", [0, 2]),
        ("observations", [-1, 0]),
        ("observations", [True, False]),
        ("beliefs", [[0.2, 0.2], [0.5, 0.5]]),
        ("beliefs", [[float("nan"), 0.2], [0.5, 0.5]]),
        ("num_timesteps", 3),
    ],
)
def test_malformed_trial(key: str, value: Any) -> None:
    with pytest.raises(ValueError):
        categorical_energy({**trial(), key: value})


def test_support_and_native_conventions() -> None:
    d = trial()
    d["filter_inputs"]["A"] = [[1, 0], [0, 1]]
    d.update(
        expected_free_energy=[[-3, 1], [2, -4]],
        expected_free_energy_convention="negative EFE",
        vfe_per_iteration=[2, 1, 0],
        variational_free_energy=[2, 1, 0],
    )
    result = trace_metrics(d)
    assert "outside model support" in result["energy_error"]
    assert "energy" not in result
    assert result["native"]["expected_free_energy"]["values"][0][0] == -3
    assert result["native"]["variational_free_energy"]["index"] == "iteration"
    d["filter_inputs"]["D"] = [0, 1]
    with pytest.raises(ValueError, match="Impossible"):
        categorical_energy(d)
    assert filter_energy({}) is None
    with pytest.raises(ValueError, match="Native validation"):
        trace_metrics({"success": False})


def gaussian() -> dict[str, Any]:
    return dict(
        inference_contract="gnn_lgssm_filter_v1",
        inference_mode="gaussian_filtering",
        initial_time="first_observation_uses_prior",
        conditioning_horizon=[1, 2],
        num_timesteps=2,
        parameters=dict(
            F=[[1]], H=[[1]], Q=[[0.5]], R=[[1]], prior_mean=[0], prior_cov=[[1]]
        ),
        controls=[[1], [42]],
        beliefs=[[0.5], [1.25]],
        observations_continuous=[[1], [1]],
        posterior_cov=[[[0.5]], [[0.5]]],
    )


def test_gaussian_control_and_observation_density() -> None:
    d = gaussian()
    r = gaussian_energy(d)
    assert r["vfe"] == pytest.approx(
        [0.5 * (math.log(4 * math.pi) + x) for x in (0.5, 0.125)]
    )
    assert r["posterior_kl_gap"] == pytest.approx([0, 0])
    d["beliefs"][1] = [0.0]
    assert gaussian_energy(d)["posterior_kl_gap"][1] > 1
    d["posterior_cov"][0] = [[0.0]]
    with pytest.raises(np.linalg.LinAlgError):
        gaussian_energy(d)
    d["conditioning_horizon"] = [2, 2]
    with pytest.raises(ValueError, match="prior-first"):
        gaussian_energy(d)


def test_separate_views() -> None:
    d = gaussian()
    result = trace_metrics(
        dict(
            model_kind="factored_continuous",
            num_timesteps=2,
            num_factors=2,
            factors=[dict(d, factor_index=i) for i in range(2)],
        )
    )
    assert result["views"]["factor 1"]["covariance_trace"] == [0.5, 0.5]
    jax = dict(
        schema="jax_execution_contract_v1",
        execution_contract="block_reset_v1",
        blocks=[dict(lower_beliefs=[[0.2, 0.8]], context_posterior=[0.9, 0.1])],
    )
    assert len(trace_metrics(jax)["views"]) == 2
    assert not trace_metrics({}).get("views")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_fixture(root: Path, *, status: str = "success", framework: str = "jax") -> Path:
    schema = "gnn_execution_handoff_v1"
    model = dict(
        model_id="a",
        artifact_stem="a",
        relative_path="a.md",
        sha256="b" * 64,
        steps=[11, 12],
    )
    script = root / "11_render_output/a/test.py"
    script.parent.mkdir(parents=True)
    script.write_text("raise AssertionError('never execute on review')")
    ident = dict(
        run_id="run",
        model_id="a",
        source_sha256=model["sha256"],
        artifact_stem="a",
        source_relative_path="a.md",
    )
    detail = dict(
        framework=framework,
        script_path=str(script),
        attempts_started=1,
        execution_time=0.01,
        success=status == "success",
        status=status,
        skipped=status == "skipped",
        _gnn_provenance=dict(
            ident, schema=schema, rendered_artifact_sha256=_sha(script)
        ),
    )
    result = f"12_execute_output/a/{framework}/simulation_data/simulation_results.json"
    items = {
        framework: dict(
            success=True,
            artifact_identities=[dict(path=str(script), sha256=_sha(script))],
        ),
        "stan": dict(
            success=False,
            unsupported=True,
            message="</script><script>alert(1)</script>",
        ),
    }
    payloads = {
        RENDER: dict(
            run_id="run",
            configuration=dict(frameworks=list(items)),
            file_results={"a": dict(ident, framework_results=items)},
        ),
        EXECUTION: dict(
            run_id="run", execution_handoff_schema=schema, execution_details=[detail]
        ),
        TYPES: dict(validation_results=[dict(file_path="a.md", valid=True)]),
        VALIDATION: dict(files_validated=[dict(parsed_input=ident, success=True)]),
        result: trial(),
    }
    for key, value in payloads.items():
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    current = root / "00_pipeline_summary/current_summary.json"
    current.parent.mkdir()
    current.write_text(
        json.dumps(
            dict(
                run_id="run",
                model_selection=[model],
                overall_status="SUCCESS",
                total_duration_seconds=1,
                steps=[
                    dict(
                        artifacts=[
                            dict(path=str(p.relative_to(root)), sha256=_sha(p))
                            for p in [script, *(root / k for k in payloads)]
                        ]
                    )
                ],
            )
        )
    )
    return root / result


def test_survey_integrity(tmp_path: Path) -> None:
    raw = run_fixture(tmp_path)
    report = survey(tmp_path)
    assert report["counts"] == {"posterior": 1, "unsupported": 1}
    dest = tmp_path / "export"
    write_survey(report, dest)
    assert len((dest / "actions.csv").read_text().splitlines()) == 5
    assert len((dest / "filter.csv").read_text().splitlines()) == 3
    assert "<script>alert" not in (dest / "index.html").read_text()
    with pytest.raises(FileExistsError):
        write_survey(report, dest)
    raw.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        survey(tmp_path)


@pytest.mark.parametrize("status", ["timed_out", "failed", "skipped"])
def test_no_credit_on_failure(status: str, tmp_path: Path) -> None:
    run_fixture(tmp_path, status=status)
    r = survey(tmp_path)["rows"][0]
    assert r["status"] == status and "energy" not in r


def test_unowned_file_never_counts(tmp_path: Path) -> None:
    raw = run_fixture(tmp_path)
    path = tmp_path / "00_pipeline_summary/current_summary.json"
    current = json.loads(path.read_text())
    current["steps"][0]["artifacts"] = [
        a
        for a in current["steps"][0]["artifacts"]
        if a["path"] != str(raw.relative_to(tmp_path))
    ]
    path.write_text(json.dumps(current))
    assert survey(tmp_path)["counts"] == {"executed": 1, "unsupported": 1}
    current["run_id"] = "foreign"
    path.write_text(json.dumps(current))
    with pytest.raises(ValueError, match="Mixed"):
        survey(tmp_path)


def test_cli_review(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_fixture(tmp_path)
    args = ["survey", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--json"]
    assert main(args + ["--read-run"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["counts"]["posterior"] == 1
    assert main(args) == 1


def stan_output() -> dict[str, Any]:
    return dict(
        framework="stan",
        model_kind="discrete",
        num_timesteps=2,
        num_actions=2,
        actions=[1],
        true_states=[0, 1],
        observations=[0, 1],
        beliefs=[[0.9, 0.1], [0.25, 0.75]],
        validation={"all_valid": True},
        log_marginal_mean=-1.25,
        rhat_max_A_est=1.01,
    )


def test_stan_transition_axis_and_fit_are_separate() -> None:
    from gnn.analysis.result_adapter import result_views

    data = stan_output()
    view = result_views(data)["joint_state"]
    assert view["transition_actions"] == [1] and "actions" not in view
    row = trace_metrics(data)
    assert row["trajectory"]["transition_actions"] == [1]
    assert row["stan_fit"] == {"log_marginal_mean": -1.25, "rhat_max_A_est": 1.01}
    assert "energy" not in row and data["actions"] == [1]
    data["validation"]["map_converged"] = True
    data["rhat_max_A_est"] = float("nan")
    row = trace_metrics(data)
    json.dumps(row, allow_nan=False)
    assert "rhat_max_A_est" not in row["stan_fit"]


@pytest.mark.parametrize("actions", [[], [0, 1], [-1], [2], [True], [0.5], None])
def test_bad_stan_transition_history(actions: Any) -> None:
    with pytest.raises(ValueError):
        trace_metrics({**stan_output(), "actions": actions})


def test_stan_rejects_ambiguous_or_failed_receipts() -> None:
    with pytest.raises(ValueError, match="Ambiguous"):
        trace_metrics({**stan_output(), "transition_actions": [0]})
    with pytest.raises(ValueError, match="Native validation failed"):
        trace_metrics({**stan_output(), "validation": {"all_valid": False}})
    with pytest.raises(ValueError, match="align"):
        trace_metrics({**stan_output(), "framework": "pymdp"})


def diagnostic_output() -> dict[str, Any]:
    data = stan_output()
    data["validation"]["conditional_f_ok"] = True
    data.update(
        stan_conditional_f=[0.5, 0.75],
        stan_conditional_f_index="observation",
        stan_conditional_f_convention="conditional F in nats",
        stan_conditional_f_quantiles={"q05": [0.25, 0.5], "q95": [0.8, 1.1]},
        num_a_est_parameters=4,
        rhat_max_A_est=1.002,
        stan_diagnostics=dict(
            profile="diagnostic",
            chains=4,
            warmup_per_chain=800,
            draws_per_chain=1000,
            rhat_max=1.002,
            ess_tail_min=874,
            ess_bulk_min=921,
            coordinates=4,
            ebfmi=[0.99, 1.05, 0.88, 1.17],
            divergences=0,
            depth_hits=0,
            sampling_seed=234,
        ),
    )
    return data


def test_native_conditional_f_export(tmp_path: Path) -> None:
    import csv

    from gnn.analysis.survey_report import write_survey

    row = trace_metrics(diagnostic_output())
    assert "energy" not in row
    assert row["stan_fit"]["diagnostics"]["ess_bulk_min"] == 921
    row["native"]["policy_history"] = {"index": "t", "values": [[0.1, 0.9]]}
    row.update(model_id="=SUM(1)", framework="stan")
    write_survey({"rows": [row]}, tmp_path / "out")
    with (tmp_path / "out/native.csv").open() as stream:
        entries = list(csv.DictReader(stream))
    assert [e["value"] for e in entries] == ["0.5", "0.75", "0.1", "0.9"]
    assert entries[0]["q05"] == "0.25" and entries[1]["q95"] == "1.1"
    assert entries[-1]["component"] == "1" and entries[-1]["q05"] == ""
    assert entries[-1]["model_id"] == "'=SUM(1)"


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("rhat_max", 1.01),
        ("chains", 1),
        ("ess_bulk_min", float("nan")),
        ("ess_tail_min", 399),
        ("divergences", 1),
        ("depth_hits", False),
        ("coordinates", 3),
        ("ebfmi", [1, 1, 1, 0.29]),
        ("ebfmi", [1, 1, 1]),
    ],
)
def test_stan_diagnostics_fail_closed(key: str, bad: Any) -> None:
    data = diagnostic_output()
    data["stan_diagnostics"][key] = bad
    with pytest.raises(ValueError, match="Stan"):
        trace_metrics(data)


@pytest.mark.parametrize("bad", [[0, 0], [1.25], [0.5, float("inf")], [True, 0.25]])
def test_stan_cost_matches_total(bad: list[Any]) -> None:
    with pytest.raises(ValueError, match="conditional"):
        trace_metrics(dict(diagnostic_output(), stan_conditional_f=bad))


def test_cli_stan_options_require_new_stan_execution(tmp_path: Path) -> None:
    destination = tmp_path / "results"
    args = ["survey", str(tmp_path / "input"), "--output-dir", str(destination)]
    (tmp_path / "input").mkdir()
    assert main([*args, "--frameworks", "pymdp", "--stan-profile", "diagnostic"]) == 1
    assert main([*args, "--frameworks", "stan", "--stan-sampling-seed", "0"]) == 1
    assert main([*args, "--read-run", "--stan-profile", "quick"]) == 1
    assert not destination.exists()


def test_cli_probe_budget_refused_before_launch(tmp_path: Path) -> None:
    source = tmp_path / "models"
    source.mkdir()
    destination = tmp_path / "report"
    args = ["survey", str(source), "--output-dir", str(destination), "--probe-timeout"]
    for invalid in (["-1"], ["601"], ["180", "--plan-only"], ["180", "--read-run"]):
        assert main([*args, *invalid]) == 1
    assert not destination.exists()


def test_partial_support_exports_keep_action_values(tmp_path: Path) -> None:
    import csv

    model = trial()
    p = model["filter_inputs"]
    p["A"] = [[1, 0], [0, 1]]
    row = trace_metrics(model)
    assert "outside model support" in row["energy_error"]
    assert "energy" not in row
    support = row["support_diagnostics"]
    assert support["outside_support_mass"] == pytest.approx([0.2, 0.45])
    assert support["predictive_surprisal"] == pytest.approx(
        [-math.log(0.5), -math.log(0.8)]
    )
    assert "vfe" not in support and "posterior_kl_gap" not in support
    for t, q in enumerate(model["beliefs"]):
        for u in range(2):
            ref = one_step_efe_components(
                q, p["A"], p["B"], u, preference_logits=p["preference_logits"]
            )
            assert support["efe_by_action"][t][u] == pytest.approx(ref.total)
    row.update(model_id="trial", framework="pymdp", source_sha256="a" * 64)
    output = tmp_path / "report"
    write_survey({"rows": [row]}, output)
    with (output / "support.csv").open() as f:
        states = list(csv.DictReader(f))
    assert len(states) == 2
    assert states[1]["source_sha256"] == "a" * 64
    assert float(states[1]["outside_support_mass"]) == pytest.approx(0.45)
    assert len((output / "actions.csv").read_text().splitlines()) == 5
    assert len((output / "filter.csv").read_text().splitlines()) == 1
    assert "outside model support" in (output / "matrix.csv").read_text()


def test_rare_support_mass_and_impossible_observation() -> None:
    model = trial()
    p = model["filter_inputs"]
    p["D"] = [1, 0]
    model["beliefs"][0] = [1, 1e-30]
    del p["preference_logits"]
    d = trace_metrics(model)["support_diagnostics"]
    assert d["outside_support_mass"] == [1e-30, 0]
    assert "efe_by_action" not in d
    p["A"] = [[0, 1], [1, 0]]
    r = trace_metrics(model)
    assert "Impossible" in r["energy_error"] and "support_diagnostics" not in r


def test_survey_efe_invariant_to_common_logit_shift() -> None:
    model = trial()
    p = model["filter_inputs"]
    p["preference_logits"] = [0, 0]
    reference = categorical_energy(model)
    p["preference_logits"] = [1e20, 1e20]
    shifted = categorical_energy(model)
    for key in ("risk", "efe_by_action"):
        np.testing.assert_allclose(shifted[key], reference[key], atol=1e-14)
    p["preference_logits"] = [-1e308, 1e308]
    with pytest.raises(ValueError, match="logit"):
        categorical_energy(model)
