#!/usr/bin/env python3
"""Diff downstream importer-check results between two GNN source trees.

GNN's own corpus (``input/gnn_files``) does not exercise every notation form
that downstream repositories use. A change that is correct for that corpus
can still turn downstream specifications red. For example, GNN #533 made
non-literal parameterizations such as ``A=Identity[30]`` an E002 error. This
canary runs the shared reader, ``python -m gnn.importers check --typecheck
--json``, over every active row of ``docs/downstream/importers.json``. It runs
once with a baseline GNN ``src/`` tree (usually the last release) and once
with a candidate tree (usually ``main``). It then reports the findings that
appear or disappear per repository.

Every input is explicit and nothing is fetched:

- ``--mirror`` is a directory holding downstream checkouts, either as
  ``<mirror>/<repo>`` or in the org mirror layout ``<mirror>/PUBLIC/<repo>``;
- ``--baseline-src`` and ``--candidate-src`` are GNN ``src`` directories
  (for a release, ``git archive v6.0.0 src | tar -x -C <dir>``);
- ``--python`` is the interpreter that runs the reader (it needs GNN's
  runtime dependencies; GNN itself comes from the given ``src`` tree).

The pin is not compared against a release (no ``--expected-tag``), so the
diff isolates behaviour changes in the reader, parser and type checker.

Exit codes: 0 report written (also when findings changed, unless
``--strict``); 1 ``--strict`` and a repository gained an error; 2 usage error.

Usage::

    python scripts/downstream_canary.py \\
        --mirror ~/Documents/Git/ActiveInferenceInstitute \\
        --baseline-src /tmp/gnn-v6.0.0/src --candidate-src src
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "docs" / "downstream" / "importers.json"

# (level, code, spec path, GNN diagnostic code or "")
FindingKey = Tuple[str, str, str, str]
Runner = Callable[[Path, Path], Dict[str, Any]]

_DIAGNOSTIC = re.compile(r"\[(GNN-[A-Z]\d+)\]")


@dataclass
class RepoDiff:
    repo: str
    status: str  # "compared", "missing-checkout", "reader-failed"
    added: List[FindingKey] = field(default_factory=list)
    removed: List[FindingKey] = field(default_factory=list)
    detail: str = ""

    @property
    def gained_error(self) -> bool:
        return any(key[0] == "error" for key in self.added)


def finding_key(finding: Dict[str, Any]) -> FindingKey:
    """Reduce one reader finding to a key that ignores message wording.

    The spec path is the message text before the first ``": "``, the reader's
    convention for per-file findings. Wording changes inside a diagnostic
    are not behaviour changes, so only the GNN diagnostic code is kept.
    """
    message = str(finding.get("message", ""))
    path = message.split(": ", 1)[0] if ": " in message else ""
    match = _DIAGNOSTIC.search(message)
    return (
        str(finding.get("level", "")),
        str(finding.get("code", "")),
        path,
        match.group(1) if match else "",
    )


def finding_counts(report: Dict[str, Any]) -> Dict[FindingKey, int]:
    counts: Dict[FindingKey, int] = {}
    for finding in report.get("findings", []):
        key = finding_key(finding)
        counts[key] = counts.get(key, 0) + 1
    return counts


def diff_reports(
    repo: str, baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> RepoDiff:
    before, after = finding_counts(baseline), finding_counts(candidate)
    added: List[FindingKey] = []
    removed: List[FindingKey] = []
    for key in sorted(set(before) | set(after)):
        delta = after.get(key, 0) - before.get(key, 0)
        added.extend([key] * max(delta, 0))
        removed.extend([key] * max(-delta, 0))
    return RepoDiff(repo, "compared", added, removed)


def active_repos(registry: Dict[str, Any]) -> List[str]:
    return [
        str(row["repo"])
        for row in registry.get("importers", [])
        if not row.get("archived")
        and (row.get("pin") or {}).get("kind") != "content-hash"
    ]


def find_checkout(mirror: Path, repo: str) -> Optional[Path]:
    for candidate in (
        mirror / repo,
        mirror / "PUBLIC" / repo,
        mirror / "PRIVATE" / repo,
    ):
        if candidate.is_dir():
            return candidate
    return None


def subprocess_runner(python: str) -> Runner:
    def run(src: Path, checkout: Path) -> Dict[str, Any]:
        env = dict(os.environ, PYTHONPATH=str(src))
        proc = subprocess.run(
            [
                python,
                "-P",
                "-m",
                "gnn.importers",
                "check",
                "--repo",
                str(checkout),
                "--typecheck",
                "--json",
            ],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(checkout.anchor),
            check=False,
        )
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"reader output is not JSON (exit {proc.returncode}): {proc.stderr.strip()[-300:]}"
            ) from exc
        if not isinstance(report, dict):
            raise RuntimeError("reader output is not a JSON object")
        return report

    return run


def run_canary(
    repos: Sequence[str],
    mirror: Path,
    baseline_src: Path,
    candidate_src: Path,
    runner: Runner,
) -> List[RepoDiff]:
    diffs: List[RepoDiff] = []
    for repo in repos:
        checkout = find_checkout(mirror, repo)
        if checkout is None:
            diffs.append(RepoDiff(repo, "missing-checkout"))
            continue
        try:
            baseline = runner(baseline_src, checkout)
            candidate = runner(candidate_src, checkout)
        except RuntimeError as exc:
            diffs.append(RepoDiff(repo, "reader-failed", detail=str(exc)))
            continue
        diffs.append(diff_reports(repo, baseline, candidate))
    return diffs


def _format_key(key: FindingKey) -> str:
    level, code, path, diagnostic = key
    return " ".join(part for part in (f"[{level}]", code, diagnostic, path) if part)


def render_text(diffs: Sequence[RepoDiff]) -> str:
    changed = [d for d in diffs if d.status == "compared" and (d.added or d.removed)]
    skipped = [d for d in diffs if d.status != "compared"]
    lines = [
        f"downstream canary: {len(diffs)} repositories, {len(changed)} changed, {len(skipped)} not compared",
    ]
    for diff in changed:
        lines.append(f"  {diff.repo}: +{len(diff.added)} -{len(diff.removed)}")
        lines.extend(f"    + {_format_key(key)}" for key in diff.added)
        lines.extend(f"    - {_format_key(key)}" for key in diff.removed)
    for diff in skipped:
        lines.append(
            f"  {diff.repo}: {diff.status}{': ' + diff.detail if diff.detail else ''}"
        )
    return "\n".join(lines)


def render_json(diffs: Sequence[RepoDiff]) -> str:
    def keys(items: Sequence[FindingKey]) -> List[Dict[str, str]]:
        return [
            dict(zip(("level", "code", "path", "diagnostic"), key)) for key in items
        ]

    return json.dumps(
        [
            {
                "repo": d.repo,
                "status": d.status,
                "added": keys(d.added),
                "removed": keys(d.removed),
                "detail": d.detail,
            }
            for d in diffs
        ],
        indent=2,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--mirror", type=Path, required=True, help="directory of downstream checkouts"
    )
    parser.add_argument(
        "--baseline-src", type=Path, required=True, help="GNN src/ tree of the baseline"
    )
    parser.add_argument(
        "--candidate-src",
        type=Path,
        required=True,
        help="GNN src/ tree of the candidate",
    )
    parser.add_argument(
        "--registry", type=Path, default=DEFAULT_REGISTRY, help="importer registry JSON"
    )
    parser.add_argument(
        "--python", default=sys.executable, help="interpreter that runs the reader"
    )
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        help="limit to this registry repo (repeatable)",
    )
    parser.add_argument("--json", action="store_true", help="print the diff as JSON")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when any repository gains an error",
    )
    args = parser.parse_args(argv)

    for label, path in (
        ("--baseline-src", args.baseline_src),
        ("--candidate-src", args.candidate_src),
    ):
        if not (path / "gnn" / "importers.py").is_file():
            print(
                f"{label} {path} is not a GNN src/ tree (no gnn/importers.py)",
                file=sys.stderr,
            )
            return 2
    if not args.mirror.is_dir():
        print(f"--mirror {args.mirror} is not a directory", file=sys.stderr)
        return 2

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    repos: Set[str] = set(active_repos(registry))
    unknown = sorted(set(args.repo) - repos)
    if unknown:
        print(
            f"--repo not an active registry row: {', '.join(unknown)}", file=sys.stderr
        )
        return 2
    selected = sorted(set(args.repo) or repos, key=str.lower)

    diffs = run_canary(
        selected,
        args.mirror,
        args.baseline_src.resolve(),
        args.candidate_src.resolve(),
        subprocess_runner(args.python),
    )
    print(render_json(diffs) if args.json else render_text(diffs))
    return 1 if args.strict and any(d.gained_error for d in diffs) else 0


if __name__ == "__main__":
    sys.exit(main())
