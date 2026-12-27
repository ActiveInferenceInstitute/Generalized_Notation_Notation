"""Join current pipeline receipts into a source-by-renderer survey."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from gnn.analysis.filter_energy import OutsideSupportError, filter_energy
from gnn.analysis.result_adapter import result_views, stan_transition_view
from gnn.analysis.stan_telemetry import stan_telemetry
from gnn.frameworks import RENDER_FRAMEWORKS
from gnn.pipeline.artifact_ownership import (
    admit_execution_summary,
    verify_owned_artifacts,
)

Record = dict[str, Any]
SCHEMA = "gnn.backend_survey/v1"
RENDER = "11_render_output/render_processing_summary.json"
EXECUTION = "12_execute_output/summaries/execution_summary.json"
VALIDATION = "6_validation_output/validation_results.json"
TYPES = "5_type_checker_output/type_check_results.json"


def _read(path: Path) -> Record:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return value


def _native(data: Record) -> Record:
    """Keep original names, axes and signs. Never convert neg_efe or average over policies."""
    native: Record = {}
    for fields in (data, data.get("metrics") or {}):
        for name in (
            "expected_free_energy",
            "efe_history",
            "efe_per_action",
            "free_energy",
            "variational_free_energy",
            "vfe_per_iteration",
            "policy_posterior",
            "policy_history",
            "stan_conditional_f",
        ):
            values = fields.get(name)
            if not isinstance(values, list) or not values or name in native:
                continue
            convention = "expected_free_energy" if name.startswith("efe") else name
            axis = fields.get(name + "_index") or data.get(name + "_index")
            if name == "vfe_per_iteration" or (
                name == "variational_free_energy"
                and data.get("vfe_per_iteration") == values
            ):
                axis = "iteration"
            native[name] = {
                "values": values,
                "index": axis or "native index",
                "convention": fields.get(convention + "_convention")
                or data.get(convention + "_convention"),
            }
    return native


def _posterior_views(data: Record) -> dict[str, Record]:
    """Preserve axes and reset boundaries in specialized trajectories."""
    if data.get("model_kind") == "factored_continuous":
        factors = data["factors"]
        if not factors or len(factors) != data["num_factors"]:
            raise ValueError("Missing continuous factors")
        views = {}
        for factor in factors:
            name = f"factor {factor['factor_index']}"
            if name in views:
                raise ValueError("Repeated continuous factor")
            view = {
                **factor,
                "num_timesteps": data["num_timesteps"],
                "model_kind": "continuous",
            }
            views[name] = result_views(view)["continuous"]
        return views
    if data.get("schema") == "jax_execution_contract_v1":
        contract = data["execution_contract"]
        series = {}
        if contract == "block_reset_v1":
            for i, block in enumerate(data["blocks"]):
                series[f"block {i} lower"] = block["lower_beliefs"]
            series["context per block"] = [
                b["context_posterior"] for b in data["blocks"]
            ]
        elif contract == "timed_soft_controller_v1":
            for i, column in enumerate(
                zip(*(step["beliefs"] for step in data["trace"]), strict=True)
            ):
                series[f"level {i}"] = list(column)
        elif contract == "episodic_contingent_v1":
            series["context per decision"] = [
                step["context_posterior"] for step in data["trace"]
            ]
        return {
            k: result_views({"beliefs": v})["joint_state"] for k, v in series.items()
        }
    if not any(
        data.get(k) for k in ("beliefs", "beliefs_by_agent", "beliefs_by_factor")
    ):
        return {}
    # The final environment state at T has no observation/posterior in a T-step rollout.
    if (
        data.get("schema_version") == "pymdp_simulation_v1"
        and len(data.get("true_states", [])) == data.get("num_timesteps", 0) + 1
    ):
        data = {**data, "true_states": data["true_states"][:-1]}
    return result_views(data)


def trace_metrics(data: Record) -> Record:
    """Validate posterior layout and retain projections separately for each agent/factor."""
    if (
        data.get("success") is False
        or (data.get("validation") or {}).get("all_valid") is False
    ):
        raise ValueError("Native validation failed")
    data = stan_transition_view(data)
    result: Record = {
        "native": _native(data),
        "schema_version": data.get("schema_version"),
        "seed": data.get(
            "random_seed", (data.get("runtime_metadata") or {}).get("random_seed")
        ),
        "inference_mode": data.get("inference_mode") or data.get("inference_estimand"),
        "versions": {
            key: v
            for key, v in data.items()
            if key.endswith("_version") and key != "schema_version"
        },
        "validation": data.get("validation"),
    }
    if data.get("framework") == "stan":
        # These characterize parameter inference, not trial filter costs.
        fit: Record = {
            key: data[key]
            for key in (
                "inference",
                "policy",
                "num_a_est_parameters",
                "A_posterior_abs_error_mean",
                "log_marginal_mean",
                "log_lik_mean",
                "obs_noise_scale_posterior_mean",
                "obs_noise_scale_rhat",
            )
            if key in data
        }
        if "rhat_max_A_est" in data and not (data.get("validation") or {}).get(
            "map_converged"
        ):
            fit["rhat_max_A_est"] = data["rhat_max_A_est"]
        fit.update(stan_telemetry(data))
        result["stan_fit"] = fit
    result["trajectory"] = {
        k: data[k]
        for k in (
            "observations",
            "actions",
            "transition_actions",
            "true_states",
            "controls",
            "observations_continuous",
            "true_states_continuous",
            "conditioning_horizon",
            "control_mode",
            "execution_contract",
            "inference",
            "rmse_vs_true",
            "mcmc_r_hat_max",
        )
        if k in data
    }
    meta = data.get("runtime_metadata") or {}
    result["versions"].update(
        {
            k: v
            for k, v in meta.items()
            if k.endswith("_version") and k != "schema_version"
        }
    )
    views = {}
    for key, view in _posterior_views(data).items():
        q = np.asarray(view["beliefs"], dtype=float)
        continuous = view.get("posterior_cov") is not None
        values: Record = {
            "steps": len(q),
            "width": q.shape[1],
            "last": q[-1].tolist(),
            "posterior": q.tolist(),
            "posterior_change_l2": np.linalg.norm(np.diff(q, axis=0), axis=1).tolist(),
        }
        if continuous:
            values.update(
                covariance_trace=np.trace(
                    view["posterior_cov"], axis1=1, axis2=2
                ).tolist(),
                family="gaussian",
            )
        else:
            values.update(
                max_posterior=q.max(axis=1).tolist(),
                family="categorical",
                max_mass_error=float(abs(q.sum(axis=1) - 1).max()),
            )
        views[key] = values
    if views:
        result["views"] = views
    try:
        energy = filter_energy(data)
        if energy is not None:
            result["energy"] = energy
            if (
                data.get("schema_version")
                in {"numpyro_simulation_v1", "pytorch_simulation_v1"}
                and "efe_by_action" in energy
            ):
                actual = np.asarray(data["efe_history"], dtype=float)
                reference = np.asarray(energy["efe_by_action"])
                if actual.shape != reference.shape or not np.isfinite(actual).all():
                    raise ValueError("Misaligned per-action EFE")
                result["max_abs_native_efe_difference"] = float(
                    np.max(abs(actual - reference))
                )
    except OutsideSupportError as exc:
        result["energy_error"] = str(exc)
        result["support_diagnostics"] = exc.diagnostics
    except (
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        ArithmeticError,
        np.linalg.LinAlgError,
    ) as exc:
        result["energy_error"] = str(exc)
    return result


def _execution(
    root: Path,
    owned: dict[str, str],
    model: Record,
    fw: str,
    render: Record,
    detail: Record,
) -> Record:
    handoff = detail["_gnn_provenance"]
    stem = model["artifact_stem"]
    script = handoff["rendered_artifact_sha256"]
    if (
        handoff["source_sha256"] != model["sha256"]
        or handoff["source_relative_path"] != model["relative_path"]
        or handoff["artifact_stem"] != stem
        or script not in {a["sha256"] for a in render.get("artifact_identities", [])}
    ):
        raise ValueError(f"Script or source mismatch for {stem}/{fw}")
    result: Record = {
        "script_sha256": script,
        "script": detail.get("script_name"),
        "seconds": detail.get("execution_time")
        if detail.get("attempts_started")
        else None,
        "peak_rss_mb": detail.get("child_peak_rss_mb"),
        "return_code": detail.get("return_code"),
        "attempts": detail.get("attempts_started"),
        "containment": detail.get("containment"),
        "sandboxed": (detail.get("execution_metadata") or {}).get("sandboxed"),
        "error_type": detail.get("error_type"),
        "samples_seconds": detail.get("execution_time_samples"),
        "cleanup_verified": detail.get("cleanup_verified"),
        "streams_drained": detail.get("streams_drained"),
        "stdout_length": detail.get("stdout_length"),
        "stderr_length": detail.get("stderr_length"),
    }
    if detail.get("skipped") or detail.get("success") is not True:
        status = (
            "skipped"
            if detail.get("skipped")
            else "timed_out"
            if detail.get("status") == "timed_out"
            else "failed"
        )
        return {
            **result,
            "status": status,
            "reason": detail.get("error") or detail.get("status"),
        }
    path = f"12_execute_output/{stem}/{fw}/simulation_data/simulation_results.json"
    if path not in owned:
        if (
            fw == "discopy"
            and f"12_execute_output/{stem}/{fw}/simulation_data/circuit_info.json"
            in owned
        ):
            return {
                **result,
                "status": "structural",
                "reason": "Circuit artifacts only",
            }
        return {
            **result,
            "status": "executed",
            "reason": "No current simulation_results.json",
        }
    result.update(artifact=path, artifact_sha256=owned[path])
    try:
        data = _read(root / path)
        aliases = {"rxinfer.jl": "rxinfer", "activeinference.jl": "activeinference_jl"}
        claimed = str(data.get("framework", fw)).lower()
        if (
            aliases.get(claimed, claimed) != fw
            or data.get("generated_script_sha256", script) != script
        ):
            raise ValueError("Result framework or script mismatch")
        metrics = trace_metrics(data)
        json.dumps(metrics, allow_nan=False)
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        ArithmeticError,
        np.linalg.LinAlgError,
    ) as exc:
        return {**result, "status": "invalid", "reason": str(exc)}
    if "views" not in metrics:
        return {
            **result,
            **metrics,
            "status": "executed",
            "reason": "No supported posterior view",
        }
    return {**result, **metrics, "status": "posterior"}


def survey(root: Path) -> Record:
    """Read one completed run. Never discover results by scanning stale output trees."""
    current = _read(root / "00_pipeline_summary/current_summary.json")
    verify_owned_artifacts(root, current)
    owned = {a["path"]: a["sha256"] for s in current["steps"] for a in s["artifacts"]}
    run = current["run_id"]
    if not run or RENDER not in owned:
        raise ValueError("Expected a current Step 11 receipt")
    render = _read(root / RENDER)
    execution = _read(root / EXECUTION) if EXECUTION in owned else {}
    if render["run_id"] != run or (execution and execution.get("run_id") != run):
        raise ValueError("Mixed survey runs")
    if execution:
        for entry in execution["execution_details"]:
            path = Path(entry["script_path"]).resolve()
            if (
                not path.is_relative_to((root / "11_render_output").resolve())
                or path.relative_to(root.resolve()).as_posix() not in owned
            ):
                raise ValueError("Script outside this run's render inventory")
        admitted = admit_execution_summary(execution)
        if not admitted or admitted["unverified_rendered_artifacts"]:
            raise ValueError("Unverified execution handoff")
    selected = {
        m["model_id"]: m for m in current["model_selection"] if 11 in m["steps"]
    }
    frameworks = render["configuration"]["frameworks"]
    if (
        not selected
        or not frameworks
        or len(set(frameworks)) != len(frameworks)
        or set(frameworks) - set(RENDER_FRAMEWORKS)
    ):
        raise ValueError("Expected models and unique render backends")
    files = {v["model_id"]: v for v in render["file_results"].values()}
    if len(files) != len(render["file_results"]) or set(files) - selected.keys():
        raise ValueError("Duplicate or foreign render receipt")
    validation = {}
    if VALIDATION in owned:
        for entry in _read(root / VALIDATION)["files_validated"]:
            ident = entry["parsed_input"]
            mid = ident["model_id"]
            if (
                ident["run_id"] != run
                or ident["source_sha256"] != selected[mid]["sha256"]
            ):
                raise ValueError("Validation source mismatch")
            validation[mid] = entry["success"]
    types = {}
    if TYPES in owned:
        for entry in _read(root / TYPES)["validation_results"]:
            types[Path(entry["file_path"]).stem] = entry["valid"]
    details = {}
    for detail in execution.get("execution_details", []):
        pair = (detail["_gnn_provenance"]["model_id"], detail["framework"])
        if pair in details:
            raise ValueError(f"Ambiguous execution for {pair}")
        details[pair] = detail
    rows = []
    for mid, model in sorted(selected.items(), key=lambda kv: kv[1]["relative_path"]):
        record = files.get(mid, {})
        if record and record["source_sha256"] != model["sha256"]:
            raise ValueError(f"Render source mismatch for {mid}")
        for fw in frameworks:
            item = record.get("framework_results", {}).get(fw, {})
            outcome: Record
            if item.get("success") is not True:
                outcome = {
                    "status": "unsupported"
                    if item.get("unsupported")
                    else "render_failed",
                    "reason": item.get("message", "Missing render receipt"),
                }
            elif (mid, fw) not in details:
                outcome = {"status": "not_run", "reason": "No execution receipt"}
            else:
                outcome = _execution(
                    root, owned, model, fw, item, details.pop((mid, fw))
                )
            rows.append(
                {
                    "model_id": mid,
                    "source": model["relative_path"],
                    "source_sha256": model["sha256"],
                    "framework": fw,
                    "validated": validation.get(mid),
                    "type_valid": types.get(model["artifact_stem"]),
                    **outcome,
                }
            )
    if details:
        raise ValueError("Execution outside admitted render scope")
    return {
        "schema": SCHEMA,
        "run_id": run,
        "frameworks": frameworks,
        "model_count": len(selected),
        "pipeline_status": current["overall_status"],
        "duration_seconds": current["total_duration_seconds"],
        "steps": [
            {
                key: s.get(key)
                for key in (
                    "script_name",
                    "status",
                    "exit_code",
                    "duration_seconds",
                    "peak_memory_mb",
                )
            }
            for s in current["steps"]
        ],
        "counts": dict(Counter(r["status"] for r in rows)),
        "rows": rows,
    }
