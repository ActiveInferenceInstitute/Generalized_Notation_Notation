"""Verify a GNN release bundle against its accepted Git tree and receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from check_distribution_artifacts import wheel_inventory

RECEIPT_NAME = "release-qualification.json"
CHECKSUM_NAME = "SHA256SUMS"
MANUSCRIPT = "output/pdf/GeneralizedNotationNotation_combined.pdf"
REQUIRED_CHECKS = {
    "repository_gates",
    "release_preflight",
    "manuscript",
    "fep_pair",
    "native_backends",
    "downstream_contracts",
}


def git(checkout: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(checkout), *args])


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_assets(
    directory: Path, required: set[str], tag: str, revision: str
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Accept the core bundle or the complete documented archive extension."""
    archives = {
        f"GNN-{tag}-offline-web.zip",
        f"GNN-{tag}-source-{revision[:8]}.tar.gz",
        f"GNN-{tag}-web.tar.gz",
    }
    entries = {entry.name: entry for entry in directory.iterdir()}
    payloads = entries.keys() - {CHECKSUM_NAME}
    if payloads not in (required, required | archives):
        raise ValueError("the release bundle has missing or unexpected assets")
    if any(not file.is_file() or file.is_symlink() for file in entries.values()):
        raise ValueError("release assets must be regular files")

    receipt = json.loads(entries[RECEIPT_NAME].read_bytes())
    if not isinstance(receipt, dict):
        raise ValueError("the qualification must be a JSON object")
    if "additional_downloads" in receipt or payloads != required:
        declared = receipt.get("additional_downloads")
        if (
            payloads != required | archives
            or not isinstance(declared, dict)
            or declared.keys() != archives
        ):
            raise ValueError("additional downloads must match the complete archive set")
        for name in sorted(archives):
            if declared[name] != digest(entries[name]):
                raise ValueError(f"additional download hash differs for {name}")
    return entries, receipt


def verify_bundle(checkout: Path, directory: Path, revision: str) -> bytes:
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("the release revision must be a full Git commit")
    if git(checkout, "rev-parse", "HEAD").decode().strip() != revision or git(
        checkout, "status", "--porcelain", "--untracked-files=all"
    ):
        raise ValueError("the checkout must be clean and at the release revision")

    project = tomllib.loads(git(checkout, "show", "HEAD:pyproject.toml").decode())
    version = project["project"]["version"]
    version_source = Path(__file__).resolve().parents[1] / "src/gnn/release_version.py"
    tag = runpy.run_path(str(version_source))["tag_for_package_version"](version)

    wheel = f"generalized_notation_notation-{version}-py3-none-any.whl"
    sdist = f"generalized_notation_notation-{version}.tar.gz"
    pdf = f"GNN-{tag}-manuscript.pdf"
    source_manifest = f"{tag}-source-manifest.json"
    bootstrap = "gnn_bootstrap.py"
    expected = {wheel, sdist, pdf, source_manifest, bootstrap, RECEIPT_NAME}
    entries, receipt = read_assets(directory, expected, tag, revision)
    tree = git(checkout, "rev-parse", "HEAD^{tree}").decode().strip()
    producer = receipt["qualified_revision"]
    if not isinstance(producer, str) or not re.fullmatch(r"[a-f0-9]{40}", producer):
        raise ValueError("the qualification producer must be a full Git commit")
    if (
        receipt["schema"] != "gnn-release-qualification/v1"
        or receipt["version"] != version
        or receipt["release_revision"] != revision
        or receipt["source_tree"] != tree
        or git(checkout, "rev-parse", f"{producer}^{{tree}}").decode().strip() != tree
    ):
        raise ValueError("release qualification does not bind the accepted Git tree")
    git(checkout, "merge-base", "--is-ancestor", producer, revision)
    if any(receipt["checks"][check]["status"] != "passed" for check in REQUIRED_CHECKS):
        raise ValueError("the release qualification roster has an incomplete check")
    companion = json.loads(git(checkout, "show", "HEAD:.github/fep-lean-pair.json"))
    if receipt["checks"]["fep_pair"]["revision"] != companion["revision"]:
        raise ValueError("the FEP qualification revision differs from the release pin")

    bootstrap_bytes = git(checkout, "show", "HEAD:interop/gnn_bootstrap.py")
    if entries[bootstrap].read_bytes() != bootstrap_bytes:
        raise ValueError("the bootstrap differs from the accepted Git tree")
    manifest_bytes = subprocess.check_output(
        [
            sys.executable,
            "-I",
            str(checkout / "interop" / bootstrap),
            "source-manifest",
            "--package-root",
            str(checkout / "src" / "gnn"),
            "--commit",
            revision,
            "--verdict-module",
            "gnn.validation.semantic_validator",
        ]
    )
    if entries[source_manifest].read_bytes() != manifest_bytes:
        raise ValueError("the source manifest differs from the accepted package source")
    if entries[pdf].read_bytes() != git(checkout, "show", f"HEAD:{MANUSCRIPT}"):
        raise ValueError("the release manuscript differs from the accepted Git tree")

    digests = {
        name: digest(entries[name]) for name in sorted(entries.keys() - {CHECKSUM_NAME})
    }
    distribution = receipt["distribution"]
    if distribution["artifacts_sha256"] != {
        "wheel": digests[wheel],
        "rebuilt_wheel": digests[wheel],
        "sdist": digests[sdist],
    }:
        raise ValueError("the distribution hashes differ from their build receipt")
    contents, metadata = wheel_inventory(entries[wheel])
    package = {
        f"src/{name}": value
        for name, value in contents.items()
        if name.startswith("gnn/")
    }
    if package != json.loads(manifest_bytes)["files"]:
        raise ValueError(
            "the wheel package files differ from the accepted package source"
        )
    if (
        metadata != distribution["metadata"]
        or metadata["Name"] != [project["project"]["name"]]
        or metadata["Version"] != [version]
        or distribution["wheel_members_verified"] != len(contents) + 1
    ):
        raise ValueError("the wheel metadata differs from the release qualification")

    for profile in ("wheel", "sdist"):
        installed = receipt["installed"][profile]
        if (
            installed["complete_acceptance"] is not True
            or installed["gnn_version"] != version
            or not installed["platform"]
            or not installed["python"]
        ):
            raise ValueError(f"the installed {profile} acceptance is incomplete")

    return "".join(f"{value}  {name}\n" for name, value in digests.items()).encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--write-checksums", action="store_true")
    args = parser.parse_args()

    try:
        expected = verify_bundle(args.checkout.resolve(), args.bundle, args.revision)
        checksums = args.bundle / CHECKSUM_NAME
        if args.write_checksums and not checksums.exists():
            with checksums.open("xb") as handle:
                handle.write(expected)
        elif checksums.read_bytes() != expected:
            raise ValueError("SHA256SUMS differs from the qualified release assets")
    except (
        BadZipFile,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Release bundle verification failed: {error}\n")
    print(f"Verified GNN release bundle for {args.revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
