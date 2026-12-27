"""Portable survey exports. One JSON record drives the matrix and CSV tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from gnn.analysis.survey import Record

FIELDS = (
    "source",
    "source_sha256",
    "model_id",
    "framework",
    "validated",
    "type_valid",
    "status",
    "reason",
    "seconds",
    "peak_rss_mb",
    "return_code",
    "script_sha256",
    "artifact",
    "artifact_sha256",
    "energy_error",
)
SERIES = (
    "vfe",
    "complexity",
    "expected_negative_log_likelihood",
    "predictive_surprisal",
    "posterior_kl_gap",
    "posterior_entropy",
)
ACTIONS = ("efe_by_action", "risk", "ambiguity", "information_gain")


def _safe(value: Any) -> Any:
    # Keep untrusted source names and backend errors passive in spreadsheets.
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@"))
        or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


def write_survey(report: Record, destination: Path) -> None:
    """Write a new report directory without replacing previous evidence."""
    text = json.dumps(report, allow_nan=False, ensure_ascii=True)
    template = Path(__file__).with_name("survey.html").read_text(encoding="utf-8")
    destination.mkdir(parents=True, exist_ok=False)
    _write_native(report["rows"], destination)
    _write_support(report["rows"], destination)
    (destination / "survey.json").write_text(text + "\n", encoding="utf-8")
    (destination / "index.html").write_text(
        template.replace("__SURVEY__", text.replace("<", "\\u003c")), encoding="utf-8"
    )
    with (
        (destination / "matrix.csv").open("w", encoding="utf-8", newline="") as matrix,
        (destination / "filter.csv").open("w", encoding="utf-8", newline="") as traces,
        (destination / "actions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as actions,
    ):
        cells, steps, scores = (
            csv.writer(matrix),
            csv.writer(traces),
            csv.writer(actions),
        )
        cells.writerow((*FIELDS, "mean_filter_vfe_nats"))
        steps.writerow(("model_id", "framework", "t", *SERIES))
        scores.writerow(("model_id", "framework", "t", "action", "efe", *ACTIONS[1:]))
        for row in report["rows"]:
            energy = row.get("energy", {})
            cells.writerow(
                [
                    *(_safe(row.get(field)) for field in FIELDS),
                    fmean(energy["vfe"]) if energy else None,
                ]
            )
            identity = (_safe(row["model_id"]), row["framework"])
            for t in range(len(energy.get("vfe", []))):
                steps.writerow((*identity, t, *(energy[field][t] for field in SERIES)))
            action_trace = energy or row.get("support_diagnostics", {})
            for t, values in enumerate(action_trace.get("efe_by_action", [])):
                for u in range(len(values)):
                    scores.writerow(
                        (
                            *identity,
                            t,
                            u,
                            *(action_trace[field][t][u] for field in ACTIONS),
                        )
                    )


def _write_support(rows: list[Record], destination: Path) -> None:
    """Keep incomplete diagnostics separate from finite filtering costs."""
    fields = ("outside_support_mass", "predictive_surprisal", "posterior_entropy")
    with (destination / "support.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        table = csv.writer(output)
        table.writerow(("model_id", "framework", "source_sha256", "t", *fields))
        for row in rows:
            support = row.get("support_diagnostics")
            if support:
                identity = (
                    _safe(row["model_id"]),
                    _safe(row["framework"]),
                    _safe(row.get("source_sha256")),
                )
                for t, values in enumerate(
                    zip(*(support[k] for k in fields), strict=True)
                ):
                    table.writerow((*identity, t, *values))


def _write_native(rows: list[Record], destination: Path) -> None:
    """Export native scalar and vector traces on their own axes and scales."""
    with (destination / "native.csv").open("w", encoding="utf-8", newline="") as output:
        table = csv.writer(output)
        table.writerow(
            (
                "model_id",
                "framework",
                "metric",
                "index",
                "step",
                "component",
                "value",
                "q05",
                "q95",
                "convention",
            )
        )
        for row in rows:
            for name, trace in row.get("native", {}).items():
                bands = (
                    row.get("stan_fit", {}).get("conditional_f_quantiles")
                    if name == "stan_conditional_f"
                    else None
                )
                for i, entry in enumerate(trace["values"]):
                    vector = isinstance(entry, list)
                    for j, value in enumerate(entry if vector else [entry]):
                        table.writerow(
                            (
                                _safe(row["model_id"]),
                                _safe(row["framework"]),
                                _safe(name),
                                _safe(trace["index"]),
                                i,
                                j if vector else None,
                                _safe(value),
                                bands["q05"][i] if bands else None,
                                bands["q95"][i] if bands else None,
                                _safe(trace.get("convention")),
                            )
                        )
