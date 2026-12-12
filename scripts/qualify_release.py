"""Run and verify direct GNN release checks without using a hosted provider.

Run named checks at a clean, exact candidate with `run`. Use `collect` to
verify their receipts, optionally with an accepted same-tree merge, reviewed
external evidence, and package build receipts. The resulting record covers
the requested checks. It is separate from the public release-bundle receipt.

A retained plan is a JSON object keyed by check name. Each entry specifies
`path` relative to the plan and the reviewed receipt's `sha256`. The FEP entry
uses the paired runtime summary. Other entries use an object with `status`,
`qualified_revision`, `source_tree`, `scope` and a nonempty `artifacts` map
of paths relative to that receipt and SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import time
import tomllib
from pathlib import Path
from typing import Any

STAGE_SCHEMA = "gnn-direct-release-stage/v1"
QUALIFICATION_SCHEMA = "gnn-direct-release-qualification/v1"
COMMANDS = {
    "release_preflight": ("bash", "run.sh", "preflight"),
    "repository_gates": ("bash", "run.sh", "gates"),
    "manuscript_custody": (
        "uv",
        "run",
        "--frozen",
        "--no-sync",
        "python",
        "scripts/z_verify_fresh_render.py",
        "--committed-only",
    ),
}
RETAINED_CHECKS = {
    "manuscript_rerender",
    "fep_pair",
    "native_backends",
    "downstream_contracts",
}
SOURCE_INPUTS = ("pyproject.toml", "uv.lock", ".github/build-requirements.txt")
FEP_REPOSITORY = "ActiveInferenceInstitute/fep_formal"


def git(checkout: Path, *args: str) -> str:
    """Read Git metadata without honoring a cached filesystem monitor."""
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", "-C", str(checkout), *args], text=True
    ).strip()


def require(condition: Any, message: str) -> None:
    """Reject a missing or inconsistent qualification input."""
    if not condition:
        raise ValueError(message)


def full_hash(value: str, length: int) -> bool:
    """Return whether a value is a full lowercase hexadecimal object identity."""
    return (
        isinstance(value, str)
        and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None
    )


def digest(path: Path) -> str:
    """Hash a regular evidence file."""
    require(
        path.is_file() and not path.is_symlink(), f"missing or nonregular file: {path}"
    )
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reviewed_path(root: Path, name: str) -> Path:
    """Locate a regular relative input confined to its evidence directory."""
    relative = Path(name)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        f"unsafe evidence path: {name}",
    )
    path = root / relative
    require(path.resolve() == path, f"evidence path traverses a symlink: {name}")
    return path


def read(path: Path) -> dict[str, Any]:
    """Read an unambiguous JSON object."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        require(len(result) == len(pairs), f"duplicate JSON key in {path}")
        return result

    require(
        path.is_file() and not path.is_symlink(),
        f"missing or nonregular receipt: {path}",
    )
    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"receipt must be a JSON object: {path}")
    return value


def write(path: Path, value: dict[str, Any]) -> None:
    """Create a new receipt while preserving previous evidence."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def source(checkout: Path, revision: str, tree: str) -> dict[str, Any]:
    """Verify exact clean source and bind the build requirements."""
    require(
        full_hash(revision, 40) and full_hash(tree, 40),
        "revision and tree must be full Git hashes",
    )
    require(
        Path(git(checkout, "rev-parse", "--show-toplevel")).resolve() == checkout,
        "checkout must be a Git root",
    )
    require(
        git(checkout, "rev-parse", "HEAD") == revision,
        "checkout revision differs from the requested source",
    )
    require(
        git(checkout, "rev-parse", "HEAD^{tree}") == tree,
        "checkout tree differs from the requested source",
    )
    require(
        not git(checkout, "status", "--porcelain", "--untracked-files=all"),
        "checkout must be clean",
    )
    index = git(checkout, "ls-files", "-v", "-z").split("\0")
    require(
        all(not row or row.startswith("H ") for row in index),
        "checkout contains hidden or unavailable tracked files",
    )
    return {
        "revision": revision,
        "tree": tree,
        "input_sha256": {name: digest(checkout / name) for name in SOURCE_INPUTS},
    }


def accepted_source(
    checkout: Path, candidate: str, accepted: str, tree: str
) -> dict[str, Any]:
    """Allow an accepted merge only if it contains the qualified tree."""
    require(full_hash(candidate, 40), "candidate must be a full Git commit hash")
    actual = source(checkout, accepted, tree)
    require(
        git(checkout, "rev-parse", f"{candidate}^{{tree}}") == tree,
        "candidate differs from the accepted tree",
    )
    git(checkout, "merge-base", "--is-ancestor", candidate, accepted)
    return actual


def uv_runtime(checkout: Path, env: dict[str, str]) -> dict[str, str]:
    """Identify the uv executable and actual Python of the selected environment."""
    uv = shutil.which("uv")
    require(uv is not None, "uv is required")
    assert uv is not None
    binary = Path(uv).resolve()
    python = subprocess.check_output(
        [
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "python",
            "-I",
            "-B",
            "-c",
            "import platform,sys; print(platform.python_implementation(),sys.version.split()[0]); print(sys.executable)",
        ],
        cwd=checkout,
        env=env,
        text=True,
    ).splitlines()
    return {
        "uv": subprocess.check_output([uv, "--version"], text=True).strip(),
        "uv_sha256": digest(binary),
        "python": python[0],
        "executable": python[1],
        "python_sha256": digest(Path(python[1]).resolve(strict=True)),
    }


def direct_receipt(
    directory: Path, name: str, expected: dict[str, Any]
) -> dict[str, Any]:
    """Revalidate a named direct check and its retained log."""
    receipt_path = directory / "receipt.json"
    receipt = read(receipt_path)
    require(
        receipt["schema"] == STAGE_SCHEMA and receipt["check"] == name,
        f"wrong receipt kind: {name}",
    )
    require(
        receipt["before"] == receipt["after"] == expected,
        f"stale source bookends: {name}",
    )
    require(
        receipt["command"] == list(COMMANDS[name]), f"unexpected check command: {name}"
    )
    require(
        receipt["exit_code"] == 0 and receipt["status"] == "passed",
        f"check did not pass: {name}",
    )
    require(
        receipt["runtime_before"] == receipt["runtime_after"],
        f"runtime changed during check: {name}",
    )
    require(
        receipt["log_sha256"] == digest(directory / "run.log"),
        f"stale retained log: {name}",
    )
    return {
        "status": "passed",
        "method": "direct",
        "runtime": receipt["runtime_before"],
        "seconds": receipt["seconds"],
        "receipt_sha256": digest(receipt_path),
        "log_sha256": receipt["log_sha256"],
    }


def run_check(args: argparse.Namespace) -> None:
    """Run a single maintained check or verify an explicitly resumed receipt."""
    checkout = args.checkout.resolve(strict=True)
    evidence = args.evidence_dir.resolve()
    require(
        not evidence.is_relative_to(checkout), "evidence must be outside the checkout"
    )
    before = source(checkout, args.revision, args.tree)
    directory = reviewed_path(evidence, args.stage)
    environment = Path(
        os.environ.get("UV_PROJECT_ENVIRONMENT", str(evidence / "environment"))
    )
    require(
        environment.is_absolute(),
        "the selected uv environment must be an absolute path",
    )
    environment = environment.resolve()
    require(
        not environment.is_relative_to(checkout),
        "the uv environment must be outside the checkout",
    )
    scratch = directory / "scratch"
    env = os.environ | {
        "TMPDIR": str(scratch),
        "TEMP": str(scratch),
        "TMP": str(scratch),
        "UV_PROJECT_ENVIRONMENT": str(environment),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if args.resume:
        receipt = direct_receipt(directory, args.stage, before)
        require(
            receipt["runtime"] == uv_runtime(checkout, env),
            "current toolchain differs from the retained check",
        )
        require(
            source(checkout, args.revision, args.tree) == before,
            "source changed during resume",
        )
        return

    evidence.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(evidence).free >= args.min_free_mib * 1024 * 1024,
        "insufficient free space for the selected check",
    )
    directory.mkdir()
    scratch.mkdir()
    started = time.monotonic()
    command = COMMANDS[args.stage]
    log = directory / "run.log"
    with log.open("xb") as stream:
        subprocess.run(
            ["uv", "sync", "--frozen", "--extra", "dev"],
            cwd=checkout,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
        toolchain_before = uv_runtime(checkout, env)
        exit_code = subprocess.run(
            command, cwd=checkout, env=env, stdout=stream, stderr=subprocess.STDOUT
        ).returncode
    after = source(checkout, args.revision, args.tree)
    toolchain_after = uv_runtime(checkout, env)
    passed = exit_code == 0 and before == after and toolchain_before == toolchain_after
    write(
        directory / "receipt.json",
        {
            "schema": STAGE_SCHEMA,
            "check": args.stage,
            "status": "passed" if passed else "failed",
            "command": list(command),
            "before": before,
            "after": after,
            "runtime_before": toolchain_before,
            "runtime_after": toolchain_after,
            "seconds": round(time.monotonic() - started, 3),
            "exit_code": exit_code,
            "log_sha256": digest(log),
        },
    )
    require(passed, f"direct check failed; see {log}")


def retained_check(
    checkout: Path, name: str, path: Path, expected: dict[str, Any]
) -> dict[str, Any]:
    """Verify a reviewed external receipt using its declared scope and identity."""
    receipt = read(path)
    require(receipt["status"] == "passed", f"retained check did not pass: {name}")
    if name == "fep_pair":
        pin = read(checkout / ".github/fep-lean-pair.json")
        require(
            pin["repository"] == FEP_REPOSITORY and full_hash(pin["revision"], 40),
            "invalid FEP pin",
        )
        require(
            receipt["gnn_revision"] == expected["revision"]
            and receipt["gnn_tree"] == expected["tree"]
            and receipt["fep_revision"] == pin["revision"],
            "stale FEP companion receipt",
        )
        rows = receipt["paired_runtime"]
        require(set(rows) == {"3.12", "3.14"}, "FEP runtime receipt is incomplete")
        for version, row in rows.items():
            stages = {"installed", "status", "finite", "continuous", "final"}
            if version == "3.14":
                stages.add("q7-source")
            require(
                row["python"].startswith(version + ".")
                and row["negative_controls_passed"] > 0
                and full_hash(row["runtime_controls_sha256"], 64)
                and set(row["stages"]) == stages
                and all(full_hash(value, 64) for value in row["stages"].values()),
                f"incomplete FEP runtime stages: {version}",
            )
        native = receipt["retained_native"]
        require(
            native["status"] == "passed" and full_hash(native["receipt_sha256"], 64),
            "missing retained Lean evidence",
        )
        return {
            "status": "passed",
            "method": "reviewed-retained",
            "revision": pin["revision"],
            "paired_runtime": rows,
            "retained_native": native,
            "receipt_sha256": digest(path),
        }

    require(
        receipt["qualified_revision"] == expected["revision"]
        and receipt["source_tree"] == expected["tree"],
        f"retained evidence has stale source: {name}",
    )
    scope = receipt["scope"]
    artifacts = receipt["artifacts"]
    require(
        isinstance(scope, str)
        and scope.strip()
        and isinstance(artifacts, dict)
        and artifacts,
        f"retained evidence requires a scope and artifacts: {name}",
    )
    for relative, shasum in artifacts.items():
        require(
            full_hash(shasum, 64)
            and digest(reviewed_path(path.parent, relative)) == shasum,
            f"stale retained artifact: {relative}",
        )
    return {
        "status": "passed",
        "method": "reviewed-retained",
        "scope": scope,
        "receipt_sha256": digest(path),
    }


def package_evidence(
    checkout: Path, directory: Path, expected: dict[str, Any], version: str
) -> dict[str, Any]:
    """Verify the established package build and installation receipt layout."""
    directory = directory.resolve(strict=True)
    receipt_path = directory / "package-build-receipt.json"
    receipt = read(receipt_path)
    require(
        receipt["status"] == "passed"
        and receipt["version"] == version
        and receipt["source_commit"] == expected["revision"]
        and receipt["source_tree"] == expected["tree"]
        and receipt["source_input_sha256"] == expected["input_sha256"],
        "stale package build receipt",
    )
    require(
        receipt["base_runtime_requirements_sha256"]
        == digest(directory / "base-runtime.txt"),
        "stale runtime requirements",
    )
    distribution_path = directory / "version-draft-distribution.json"
    require(
        receipt["distribution_receipt_sha256"] == digest(distribution_path),
        "stale distribution receipt",
    )
    distribution = read(distribution_path)
    wheel = f"generalized_notation_notation-{version}-py3-none-any.whl"
    sdist = f"generalized_notation_notation-{version}.tar.gz"
    # The collector also runs under an isolated Python before GNN is installed.
    version_source = Path(__file__).resolve().parents[1] / "src/gnn/release_version.py"
    tag = runpy.run_path(str(version_source))["tag_for_package_version"](version)
    bundle = directory / "checksum-inputs"
    assets = {
        wheel,
        sdist,
        f"GNN-{tag}-manuscript.pdf",
        "gnn_bootstrap.py",
        f"{tag}-source-manifest.json",
    }
    require(
        set(receipt["checksum_inputs"]) == assets, "package asset roster is incomplete"
    )
    for name, shasum in receipt["checksum_inputs"].items():
        require(
            digest(reviewed_path(bundle, name)) == shasum,
            f"stale package asset: {name}",
        )
    hashes = receipt["checksum_inputs"]
    require(
        hashes[f"GNN-{tag}-manuscript.pdf"]
        == digest(checkout / "output/pdf/GeneralizedNotationNotation_combined.pdf")
        and hashes["gnn_bootstrap.py"] == digest(checkout / "interop/gnn_bootstrap.py")
        and read(bundle / f"{tag}-source-manifest.json")["commit"]
        == expected["revision"],
        "packaged manuscript, bootstrap or source manifest differs from the accepted checkout",
    )
    require(
        distribution["artifacts_sha256"]
        == {
            "wheel": hashes[wheel],
            "rebuilt_wheel": hashes[wheel],
            "sdist": hashes[sdist],
        },
        "distribution artifact digests disagree",
    )
    installed = {}
    for name, artifact in (("wheel", wheel), ("sdist", sdist)):
        path = directory / f"version-installed-{name}.json"
        item = read(path)
        binding = receipt["installed"][name]
        require(
            binding["acceptance_receipt_sha256"] == digest(path)
            and binding["artifact_sha256"] == hashes[artifact]
            and binding["python"] == item["python"]
            and binding["platform"] == item["platform"]
            and item["complete_acceptance"] is True
            and item["gnn_version"] == version
            and all(
                item.get(key)
                for key in ("python", "platform", "architecture", "profile")
            ),
            f"installed {name} evidence is incomplete or stale",
        )
        installed[name] = {
            key: item[key] for key in ("python", "platform", "architecture", "profile")
        }
        installed[name]["receipt_sha256"] = digest(path)
    return {
        "status": "passed",
        "receipt_sha256": digest(receipt_path),
        "installed": installed,
    }


def collect(args: argparse.Namespace) -> None:
    """Create a receipt for only the explicitly required and validated checks."""
    checkout = args.checkout.resolve(strict=True)
    evidence = args.evidence_dir.resolve(strict=True)
    output = args.output.resolve()
    require(
        not evidence.is_relative_to(checkout) and not output.is_relative_to(checkout),
        "evidence and output must be outside the checkout",
    )
    accepted = args.accepted_revision or args.revision
    before = accepted_source(checkout, args.revision, accepted, args.tree)
    candidate = before | {"revision": args.revision}
    handoff = {}
    if args.retained_plan:
        plan = args.retained_plan.resolve(strict=True)
        handoff = read(plan)
        require(set(handoff) <= RETAINED_CHECKS, "unknown retained check")
    requested = set(args.require)
    require(requested, "declare the required check scope")
    check_results = {}
    for name in sorted(requested):
        if name in COMMANDS:
            check_results[name] = direct_receipt(evidence / name, name, candidate)
        else:
            require(name in handoff, f"missing required retained check: {name}")
            binding = handoff[name]
            path = reviewed_path(plan.parent, binding["path"])
            require(
                full_hash(binding["sha256"], 64) and digest(path) == binding["sha256"],
                f"stale reviewed receipt: {name}",
            )
            check_results[name] = retained_check(checkout, name, path, candidate)
    version = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    package = (
        package_evidence(checkout, args.package, before, version)
        if args.package
        else None
    )
    require(
        not args.require_package or package is not None,
        "missing required package evidence",
    )
    require(
        accepted_source(checkout, args.revision, accepted, args.tree) == before,
        "source changed during qualification",
    )
    write(
        output,
        {
            "schema": QUALIFICATION_SCHEMA,
            "status": "passed",
            "qualified_revision": args.revision,
            "release_revision": accepted,
            "source_tree": args.tree,
            "version": version,
            "checks": check_results,
            "package": package,
            "unmeasured": args.unmeasured,
            "source_before": before,
            "source_after": before,
        },
    )


def main() -> int:
    """Admit arguments and report precise release qualification errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    run = commands.add_parser(
        "run", help="execute or resume one maintained local check"
    )
    complete = commands.add_parser(
        "collect", help="verify retained evidence and record the requested scope"
    )
    for command in (run, complete):
        command.add_argument("checkout", type=Path)
        command.add_argument("revision", help="full qualified Git commit")
        command.add_argument("tree", help="full qualified Git tree")
        command.add_argument("--evidence-dir", type=Path, required=True)
    run.add_argument("--stage", choices=COMMANDS, required=True)
    run.add_argument(
        "--resume",
        action="store_true",
        help="verify an existing stage instead of rerunning it",
    )
    run.add_argument(
        "--min-free-mib",
        type=int,
        default=0,
        help="minimum free scratch space before execution",
    )
    complete.add_argument(
        "--accepted-revision",
        help="same-tree accepted Git commit containing the qualified commit",
    )
    complete.add_argument(
        "--require",
        action="append",
        choices=sorted(COMMANDS.keys() | RETAINED_CHECKS),
        required=True,
    )
    complete.add_argument("--retained-plan", type=Path)
    complete.add_argument(
        "--package", type=Path, help="directory of standard package build receipts"
    )
    complete.add_argument("--require-package", action="store_true")
    complete.add_argument("--unmeasured", action="append", default=[])
    complete.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.operation == "run":
            require(args.min_free_mib >= 0, "minimum free space must be nonnegative")
            run_check(args)
        else:
            collect(args)
    except (
        KeyError,
        OSError,
        IndexError,
        TypeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Direct release qualification failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
