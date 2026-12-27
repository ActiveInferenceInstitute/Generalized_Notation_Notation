"""Command boundary for a new pipeline survey or a read-only receipt review."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from gnn.cli.helpers import EXIT_ERROR, EXIT_SUCCESS, EXIT_WARNING, _print_envelope


def _launch(args: argparse.Namespace) -> tuple[Path, int]:
    from gnn.pipeline.admission import validate_worker_count
    from gnn.render.processor.receipts import parse_frameworks_selection

    target = args.target.resolve()
    if not target.is_dir():
        raise ValueError("Expected a model directory")
    destination = args.output_dir.resolve()
    if destination.is_relative_to(target):
        raise ValueError("Choose a fresh output directory outside the input tree")
    validate_worker_count(args.workers, field_name="workers")
    from gnn.render.admission import admit_simulation_parameters

    frameworks, _ = parse_frameworks_selection(args.frameworks)
    stan = {
        k: v
        for k, v in (
            ("profile", args.stan_profile),
            ("sampling_seed", args.stan_sampling_seed),
        )
        if v is not None
    }
    simulation = admit_simulation_parameters(
        {"stan": stan}, frameworks=frameworks or ()
    )
    root = destination / "pipeline"
    command = [
        sys.executable,
        "-m",
        "gnn.main",
        "--target-dir",
        str(target),
        "--output-dir",
        str(root),
        "--only-steps",
        "3,5,6,11" if args.plan_only else "3,5,6,11,12",
        "--frameworks",
        args.frameworks,
        "--execution-workers",
        str(args.workers),
        "--execution-summary-detail",
        "--timeout",
        str(args.timeout),
    ]
    if simulation:
        command.extend(["--simulation-params", json.dumps(simulation, sort_keys=True)])
    if args.timeout < 1:
        raise ValueError("Timeout must be positive")
    from gnn.utils.runtime_safety.framework_availability import (
        PROBE_TIMEOUT_ENV,
        framework_probe_timeout,
    )

    env = os.environ.copy()
    if args.probe_timeout is not None:
        env[PROBE_TIMEOUT_ENV] = str(args.probe_timeout)
    budget = framework_probe_timeout(env.get(PROBE_TIMEOUT_ENV))
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "pipeline.log").open("xb") as log:
        if not args.plan_only:
            log.write(
                f"Backend availability timeout: {budget:g} seconds before deadline clipping\n".encode()
            )
            log.flush()
        process = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, check=False, env=env
        )
    return root, process.returncode


def _cmd_survey(args: argparse.Namespace) -> int:
    """Run trusted models, or audit the current artifacts without executing any model."""
    from gnn.analysis.survey import survey
    from gnn.analysis.survey_report import write_survey

    try:
        if args.probe_timeout is not None and (args.read_run or args.plan_only):
            raise ValueError("--probe-timeout requires a new execution")
        if args.read_run:
            if args.stan_profile is not None or args.stan_sampling_seed is not None:
                raise ValueError("Stan sampling options cannot modify a recorded run")
            root = args.target
            code = 0
        else:
            root, code = _launch(args)
        data = survey(root)
        destination = args.output_dir if args.read_run else args.output_dir / "report"
        write_survey(data, destination)
        counts = data["counts"]
        failed = (
            code not in (0, 2)
            or data["pipeline_status"] == "FAILED"
            or any(
                counts.get(key)
                for key in ("failed", "render_failed", "timed_out", "invalid")
            )
        )
        incomplete = (
            code == 2
            or data["pipeline_status"] != "SUCCESS"
            or any(counts.get(k) for k in ("not_run", "skipped", "executed"))
            or any(
                r.get("energy_error")
                or r["validated"] is not True
                or r["type_valid"] is not True
                for r in data["rows"]
            )
        )
        state = "error" if failed else "warning" if incomplete else "success"
        summary = {
            "counts": counts,
            "run_id": data["run_id"],
            "dashboard": str(destination / "index.html"),
            "receipt": str(destination / "survey.json"),
        }
        if args.json:
            _print_envelope(state, data=summary, command="survey")
        else:
            print(f"{state} · {counts}\n{destination / 'index.html'}")
        return EXIT_ERROR if failed else EXIT_WARNING if incomplete else EXIT_SUCCESS
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
    ) as exc:
        if args.json:
            _print_envelope("error", error=str(exc), command="survey")
        else:
            print(f"Survey failed: {exc}", file=sys.stderr)
        return EXIT_ERROR
