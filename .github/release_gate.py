"""Collect release workflow readiness without rerunning accepted work.

Uses the authenticated GitHub CLI. This is a workflow-status gate, not a
substitute for independent artifact, manuscript or scientific acceptance.
Release qualification observes main workflow-dispatch runs and tag-push
runs separately. Dispatch fills only missing main workflow-dispatch runs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

REPOSITORY = "ActiveInferenceInstitute/Generalized_Notation_Notation"
WORKFLOWS = (
    "ci.yml",
    "comprehensive-native-coverage.yml",
    "installed-platforms.yml",
    "local-gates.yml",
    "mcp-audit.yml",
    "docs-audit.yml",
    "actionlint.yml",
    "codeql.yml",
    "fep-lean-paired-revision.yml",
    "geo-infer-interchange.yml",
    "rxinfer.yml",
    "full-extras.yml",
    "gridworld.yml",
    "supply-chain-audit.yml",
    "pair-pin-freshness.yml",
    "custody-re-render.yml",
)

# A successful run with a partial matrix is not a release qualification.
REQUIRED_MATRIX_JOBS = {
    "ci.yml": {
        "test (3.13)",
        "test (3.14)",
        "pytest (3.12)",
        "quality (3.12)",
        "pipeline-contracts",
        "extras",
        "security",
    },
    "comprehensive-native-coverage.yml": {
        f"Comprehensive native ({python})" for python in ("3.12", "3.13", "3.14")
    },
    "installed-platforms.yml": {
        "installed (ubuntu-latest, 3.12)",
        "installed (ubuntu-latest, 3.13)",
        "installed (ubuntu-latest, 3.14)",
        "installed (macos-latest, 3.14)",
        "installed (windows-latest, 3.14)",
        "container (linux/amd64, 3.14)",
    },
    "fep-lean-paired-revision.yml": {"fep-lean-pair (3.12)", "fep-lean-pair (3.14)"},
}


def gh(*arguments: str) -> Any:
    return json.loads(
        subprocess.check_output(["gh", *arguments], text=True, timeout=120)
    )


def pages(endpoint: str, key: str) -> list[dict]:
    result = []
    page = 1
    while page <= 1000:
        separator = "&" if "?" in endpoint else "?"
        data = gh("api", f"{endpoint}{separator}per_page=100&page={page}")[key]
        result.extend(data)
        if len(data) < 100:
            return result
        page += 1
    raise RuntimeError("Actions pagination exceeded the bounded collection limit")


def evaluate(
    runs: list[dict],
    jobs: list[dict],
    revision: str,
    *,
    required_jobs: set[str] | None = None,
) -> dict:
    """Require the newest run/attempt, exact head and every declared job."""
    if not runs:
        return {"state": "missing"}
    run = max(runs, key=lambda item: (item["run_number"], item["run_attempt"]))
    timings = []
    for job in jobs:
        if job.get("started_at") and job.get("completed_at"):
            start = datetime.datetime.fromisoformat(
                job["started_at"].replace("Z", "+00:00")
            )
            end = datetime.datetime.fromisoformat(
                job["completed_at"].replace("Z", "+00:00")
            )
            timings.append(
                {"name": job["name"], "seconds": (end - start).total_seconds()}
            )
    result = {"run": run, "jobs": jobs, "job_timings": timings}
    missing_jobs = sorted((required_jobs or set()) - {job.get("name") for job in jobs})
    if missing_jobs:
        result["missing_jobs"] = missing_jobs
    if run["head_sha"] != revision:
        result["state"] = "wrong_source"
    elif run["status"] != "completed":
        result["state"] = "pending"
    elif run["conclusion"] != "success":
        result["state"] = "failed"
    elif (
        missing_jobs
        or not jobs
        or any(
            job["status"] != "completed" or job["conclusion"] != "success"
            for job in jobs
        )
    ):
        result["state"] = "incomplete_jobs"
    else:
        result["state"] = "success"
    return result


def filter_runs(runs: list[dict], ref: str, event: str | None) -> list[dict]:
    """Main and tag workflows at one commit remain independent qualifications."""
    return [
        run
        for run in runs
        if run["head_branch"] == ref and (event is None or run["event"] == event)
    ]


def release_ready(observations: dict[str, dict]) -> bool:
    """Require a successful observation for each workflow in the declared roster."""
    return (
        bool(WORKFLOWS)
        and observations.keys() == set(WORKFLOWS)
        and all(result["state"] == "success" for result in observations.values())
    )


def inspect(
    workflow: str, revision: str, ref: str, event: str | None
) -> tuple[str, dict]:
    workflow_endpoint = f"repos/{REPOSITORY}/actions/workflows/{workflow}"
    endpoint = f"{workflow_endpoint}/runs?head_sha={revision}"
    if event:
        endpoint += f"&event={event}"
    runs = filter_runs(pages(endpoint, "workflow_runs"), ref, event)
    if not runs:
        workflow_state = gh("api", workflow_endpoint)["state"]
        return workflow, {
            "state": "missing" if workflow_state == "active" else "workflow_inactive",
            "workflow_state": workflow_state,
        }
    latest = max(runs, key=lambda item: (item["run_number"], item["run_attempt"]))
    # Attempt-specific jobs: a successful earlier attempt cannot fill missing jobs.
    jobs = pages(
        f"repos/{REPOSITORY}/actions/runs/{latest['id']}/attempts/{latest['run_attempt']}/jobs",
        "jobs",
    )
    return workflow, evaluate(
        runs, jobs, revision, required_jobs=REQUIRED_MATRIX_JOBS.get(workflow)
    )


def resolve_ref(ref: str) -> str:
    endpoint = f"repos/{REPOSITORY}/commits/{quote(ref, safe='')}"
    revision: str = gh("api", endpoint)["sha"]
    return revision


def dispatch_workflow(workflow: str, ref: str) -> None:
    subprocess.run(
        ["gh", "workflow", "run", workflow, "--repo", REPOSITORY, "--ref", ref],
        check=True,
        timeout=90,
    )


def main(
    argv: list[str] | None = None,
    *,
    read_ref: Callable[[str], str] = resolve_ref,
    observe: Callable[[str, str, str, str | None], tuple[str, dict]] = inspect,
    request_dispatch: Callable[[str, str], None] = dispatch_workflow,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Full immutable Git commit")
    parser.add_argument(
        "--ref", required=True, help="Remote branch or tag resolving to that commit"
    )
    parser.add_argument(
        "--event",
        choices=("push", "pull_request", "workflow_dispatch"),
        help="Use workflow_dispatch for release main and push for the version tag",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dispatch-missing",
        action="store_true",
        help="Dispatch missing workflow_dispatch runs on main",
    )
    args = parser.parse_args(argv)
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full commit SHA")
    if args.dispatch_missing and (
        args.ref != "main" or args.event != "workflow_dispatch"
    ):
        parser.error("--dispatch-missing requires --ref main --event workflow_dispatch")
    if read_ref(args.ref) != args.revision:
        parser.error("remote ref no longer resolves to requested revision")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        observations = dict(
            executor.map(
                lambda name: observe(name, args.revision, args.ref, args.event),
                WORKFLOWS,
            )
        )
    dispatches: list[str] = []
    receipt = {
        "repository": REPOSITORY,
        "revision": args.revision,
        "ref": args.ref,
        "event": args.event,
        "ready": False,
        "workflows": observations,
        "dispatched": dispatches,
        "state": "dispatching" if args.dispatch_missing else "observing",
    }
    # Reserve before any dispatch; reuse refuses without launching more work.
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
    if args.dispatch_missing:
        for name, result in observations.items():
            if result["state"] == "missing":
                # An exact candidate run may have appeared during collection.
                _, latest = observe(name, args.revision, args.ref, args.event)
                observations[name] = latest
                if latest["state"] != "missing":
                    continue
                if read_ref(args.ref) != args.revision:
                    raise RuntimeError("remote ref moved before dispatch")
                request_dispatch(name, args.ref)
                dispatches.append(name)
                args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    if read_ref(args.ref) != args.revision:
        raise RuntimeError(
            "remote ref moved during collection; observation cannot qualify the ref"
        )
    ready = release_ready(observations)
    receipt = {
        "repository": REPOSITORY,
        "revision": args.revision,
        "ref": args.ref,
        "observed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "event": args.event,
        "ready": ready,
        "workflows": observations,
        "dispatched": dispatches,
        "scope": "Workflow status only; artifact/source/native/manuscript verification remains required.",
    }
    # Unique output files preserve failed and pending observations for review.
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    for name, result in observations.items():
        print(f"{name}: {result['state']}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
