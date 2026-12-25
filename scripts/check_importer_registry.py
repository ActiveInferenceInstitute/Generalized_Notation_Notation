#!/usr/bin/env python3
"""Check the downstream importer registry against the prose registry and origin.

``docs/downstream/importers.json`` is the machine-readable projection of
``docs/downstream/README.md``: one row per repository that applies GNN, the
file that records the upstream revision it consumes, how many specifications it
carries, and the workflow job that publishes its conformance context.

Two registries that can disagree are worse than one, so this gate makes them
one artifact in two forms:

- **Offline (default, deterministic, no network).** Schema and enum checks,
  one row per repository, docs <-> JSON parity in both directions, pin parity
  between each row's tag and commit as this repository's tags resolve them,
  the registry's upstream tag, release and tracked source manifest, and the
  spec-count contract per row kind (``spec`` rows carry at least one
  specification, ``pin-only`` rows carry none). Rows may hold different
  releases: the registry records the release each member actually declares,
  not one estate-wide pin.
- **Online (``--online``).** Checks archive status and resolves each public default branch to one commit,
  compares the pin file at that commit with the registry, verifies content-hash
  owner bytes at the pinned upstream commit, checks the named workflow for the
  named job, and confirms the row's
  repository publishes the ``.github/GNN.md`` pointer that records what the job
  parses. This is the drift detector; it needs ``gh`` and network access, so it
  is never part of the local gate. JSON includes the source revision and
  observation state for each repository checked.

A row is evidence of a declaration, not of a passing run: the registry says
what a repository pins and where its evidence lives, and the repository's own
workflow decides whether that evidence is green.

Usage::

    uv run --frozen --no-sync python scripts/check_importer_registry.py --strict
    uv run --frozen --no-sync python scripts/check_importer_registry.py --online
Local ``--repo`` checks also require an independently trusted source manifest
and digest; select the prepared target with ``--importer-python``. See the
interoperability guide for the separate installed/source admission boundaries.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    TypedDict,
)

ROOT = Path(__file__).resolve().parents[1]
_version_tools = runpy.run_path(str(ROOT / "src/gnn/release_version.py"))
is_release_tag = _version_tools["is_release_tag"]
REGISTRY = ROOT / "docs" / "downstream" / "importers.json"
PROSE = ROOT / "docs" / "downstream" / "README.md"
BOOTSTRAP = ROOT / "interop" / "gnn_bootstrap.py"
BOOTSTRAP_SHA256 = "0f3b31109801c3decf3fd3c5803743cececaf0b1bdfd8c0f47d8211edad9d0f9"
UPSTREAM_REPOSITORY = "ActiveInferenceInstitute/Generalized_Notation_Notation"
SOURCE_MANIFEST_SCHEMA = "gnn-importer-source/v1"

# A fresh target process authenticates and executes the same checked bytes
# before importing GNN. Source selection exposes only the requested GNN package,
# never its unadmitted parent directory to general import resolution.
_BOOTSTRAP_RUNNER = """\
import hashlib
import importlib.abc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
path = Path(sys.argv[1])
payload = path.read_bytes()
if hashlib.sha256(payload).hexdigest() != sys.argv[2]:
    raise ValueError("reviewed bootstrap digest mismatch")
arguments = sys.argv[3:]
module = ModuleType("_registry_reviewed_gnn_bootstrap")
module.__file__ = str(path)
sys.modules[module.__name__] = module
exec(compile(payload, str(path), "exec", dont_inherit=True), module.__dict__)
if arguments[arguments.index("--origin-mode") + 1] == "source":
    root = Path(arguments[arguments.index("--package-root") + 1])
    class SelectedGnn(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "gnn":
                return None
            return importlib.util.spec_from_file_location(
                fullname, root / "__init__.py",
                submodule_search_locations=[str(root)],
            )
    sys.meta_path.insert(0, SelectedGnn())
status = module.main(arguments)
if path.read_bytes() != payload:
    raise ValueError("reviewed bootstrap changed during the verdict")
raise SystemExit(status)
"""

SCHEMA = "gnn-importer-registry/v1"
EVIDENCE_CATEGORIES = (
    "installed_import",
    "source_pin",
    "cli_invocation",
    "paired_interchange",
    "conformance",
    "reference",
)

KINDS = ("spec", "pin-only", "contract")
PIN_KINDS = ("file", "dependency", "content-hash")
VISIBILITIES = ("public", "private")

#: The one command a member runs instead of carrying its own pin reader.
CANONICAL_IMPORTER_ARM = "python -m gnn.importers check --repo ."

#: How a member reaches the canonical reader. ``direct`` is the only kind that
#: needs no member-side copy; ``wrapper`` is for a gate whose language cannot
#: import it and records the file that shells out; ``upstream`` is the reader's
#: own repository, which is not an importer of itself.
INSTALL_KINDS = ("direct", "wrapper", "upstream")

#: The documentation hub every member publishes, and the flattened indexes some
#: add beside it. A member's declared hub must be one of these, so a typo in the
#: contract cannot pass as a path.
DOCS_HUBS = ("docs/README.md",)
DOCS_FLAT_INDEXES = ("docs/INDEX.md", "docs/documentation-index.md")

#: The template's own manuscript producer: the filename the docxology render
#: pipeline invokes before a PDF render.
CANONICAL_MANUSCRIPT_PRODUCER = "scripts/z_generate_manuscript_variables.py"

#: Markers that bound the contract's member table, so prose parity is a set
#: comparison rather than a scan of every repository name in the document.
MEMBERS_START = "<!-- gnn-fep-members:start -->"
MEMBERS_END = "<!-- gnn-fep-members:end -->"

_ROW_RE = re.compile(r"^\|\s*\[([^\]]+)\]\([^)]+\)")
_ORIGIN_HEAD_QUERY = """query ($name: String!) {
  repository(owner: "ActiveInferenceInstitute", name: $name) {
    isPrivate
    isArchived
    defaultBranchRef { target { oid } }
  }
}"""


class Findings:
    """Collect findings with a level and a stable code."""

    def __init__(self) -> None:
        self.items: List[Dict[str, str]] = []

    def error(self, code: str, message: str) -> None:
        self.items.append({"level": "error", "code": code, "message": message})

    def warning(self, code: str, message: str) -> None:
        self.items.append({"level": "warning", "code": code, "message": message})

    @property
    def failed(self) -> bool:
        return any(item["level"] == "error" for item in self.items)


def load_registry(path: Path = REGISTRY) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: registry must be a JSON object")
    return payload


def prose_repositories(path: Path = PROSE) -> Set[str]:
    """Return every repository named by a table row in the prose registry."""
    names: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _ROW_RE.match(line)
        if match:
            names.add(match.group(1))
    return names


def _require(condition: bool, findings: Findings, code: str, message: str) -> None:
    if not condition:
        findings.error(code, message)


def _tag_commit(tag: str) -> Optional[str]:
    """Return the commit a release tag names in this repository, or ``None``.

    The registry records a pin per member, and members legitimately hold
    different releases while the estate cuts over. The offline check therefore
    resolves each pin's tag against this repository's own tags instead of
    requiring every row to equal the newest release.
    """
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "rev-parse",
                "--verify",
                f"refs/tags/{tag}^{{commit}}",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _tag_tree(tag: str) -> Optional[str]:
    """Return the root tree a release tag names in this repository, or ``None``."""
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "rev-parse",
                "--verify",
                f"refs/tags/{tag}^{{tree}}",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def former_commits(registry: Dict[str, Any]) -> Dict[str, str]:
    """Return the commit each release tag named before the history rewrite.

    The rewrite of 24 December 2026 gave every release tag a new commit with the
    same tree. ``rewritten_tags`` records both, so a pin that names the former
    commit can be told apart from a pin that names no release at all.
    """
    records = registry.get("rewritten_tags")
    if not isinstance(records, dict):
        return {}
    return {
        tag: record["former_commit"]
        for tag, record in records.items()
        if isinstance(record, dict) and isinstance(record.get("former_commit"), str)
    }


def check_rewritten_tags(registry: Dict[str, Any], findings: Findings) -> None:
    """Check each recorded rewrite against this repository's own tags."""
    records = registry.get("rewritten_tags")
    if records is None:
        return
    if not isinstance(records, dict) or not records:
        findings.error("rewritten-tags", "rewritten_tags must be a non-empty object")
        return
    for tag, record in sorted(records.items()):
        record = record if isinstance(record, dict) else {}
        hashes = [record.get(k) for k in ("former_commit", "commit", "tree")]
        if not is_release_tag(tag) or not all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value)
            for value in hashes
        ):
            findings.error(
                "rewritten-tag-shape",
                f"{tag}: needs a release tag and three 40-character hashes "
                "(former_commit, commit, tree)",
            )
            continue
        _require(
            _tag_commit(tag) == record["commit"] and _tag_tree(tag) == record["tree"],
            findings,
            "rewritten-tag-drift",
            f"{tag}: this repository's tag does not name the recorded commit and tree",
        )


def check_schema(registry: Dict[str, Any], findings: Findings) -> None:
    _require(
        registry.get("schema") == SCHEMA,
        findings,
        "schema-id",
        f"registry schema is {registry.get('schema')!r}, expected {SCHEMA!r}",
    )
    upstream = registry.get("upstream")
    upstream = upstream if isinstance(upstream, dict) else {}
    _require(
        is_release_tag(upstream.get("tag")),
        findings,
        "upstream-tag",
        "upstream.tag must be a versioned release tag",
    )
    _require(
        isinstance(upstream.get("commit"), str)
        and bool(re.fullmatch(r"[0-9a-f]{40}", upstream["commit"])),
        findings,
        "upstream-commit",
        "upstream.commit must be a 40-character commit hash",
    )
    rows = registry.get("importers")
    _require(
        isinstance(rows, list) and bool(rows),
        findings,
        "rows",
        "importers must be a non-empty list",
    )
    if not isinstance(rows, list):
        return

    seen: Set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            findings.error("row-shape", f"row is not an object: {row!r}")
            continue
        repo = row.get("repo")
        if not isinstance(repo, str) or not repo:
            findings.error("row-repo", f"row has no repo name: {row!r}")
            continue
        if repo in seen:
            findings.error("row-duplicate", f"{repo}: listed more than once")
        seen.add(repo)
        _require(
            row.get("kind") in KINDS,
            findings,
            "row-kind",
            f"{repo}: kind {row.get('kind')!r} not in {KINDS}",
        )
        _require(
            row.get("visibility") in VISIBILITIES,
            findings,
            "row-visibility",
            f"{repo}: visibility {row.get('visibility')!r} not in {VISIBILITIES}",
        )
        _require(
            isinstance(row.get("archived", False), bool),
            findings,
            "row-archived",
            f"{repo}: archived must be a boolean when declared",
        )
        categories = row.get("evidence_categories")
        _require(
            isinstance(categories, list)
            and bool(categories)
            and all(isinstance(c, str) and c in EVIDENCE_CATEGORIES for c in categories)
            and len(categories)
            == len(set(c for c in categories if isinstance(c, str))),
            findings,
            "row-evidence-categories",
            f"{repo}: evidence_categories must be a nonempty unique list from {EVIDENCE_CATEGORIES}",
        )
        specs = row.get("specs") or {}
        _require(
            isinstance(specs.get("count"), int) and specs.get("count", -1) >= 0,
            findings,
            "row-spec-count",
            f"{repo}: specs.count must be a non-negative integer",
        )
        conformance = row.get("conformance")
        if not row.get("archived", False):
            _require(
                isinstance(conformance, dict)
                and isinstance(conformance.get("local_arm"), str)
                and bool(conformance["local_arm"].strip()),
                findings,
                "conformance-local-arm",
                f"{repo}: an active row must record conformance.local_arm, "
                "the local command that runs its GNN conformance",
            )
        pin = row.get("pin")
        if pin is None:
            _require(
                row.get("kind") == "contract",
                findings,
                "row-pin-missing",
                f"{repo}: only a contract row may omit its pin",
            )
            continue
        if not isinstance(pin, dict):
            findings.error("row-pin", f"{repo}: pin must be an object or null")
            continue
        _require(
            pin.get("kind") in PIN_KINDS,
            findings,
            "pin-kind",
            f"{repo}: pin.kind {pin.get('kind')!r} not in {PIN_KINDS}",
        )
        _require(
            isinstance(pin.get("path"), str) and bool(pin.get("path")),
            findings,
            "pin-path",
            f"{repo}: pin.path is empty",
        )


def check_docs_parity(registry: Dict[str, Any], findings: Findings) -> None:
    rows = registry.get("importers") or []
    registry_names = {
        row["repo"] for row in rows if isinstance(row, dict) and row.get("repo")
    }
    documented = prose_repositories()
    for missing in sorted(registry_names - documented):
        findings.error(
            "docs-missing-row",
            f"{missing}: in importers.json but not in docs/downstream/README.md",
        )
    for extra in sorted(documented - registry_names):
        findings.error(
            "registry-missing-row",
            f"{extra}: in docs/downstream/README.md but not in importers.json",
        )

    prose_categories: Dict[str, List[str]] = {}
    for line in PROSE.read_text(encoding="utf-8").splitlines():
        match = _ROW_RE.match(line)
        if not match:
            continue
        repo = match.group(1)
        marker = re.search(r"<!-- evidence_categories: ([a-z_, ]+) -->", line)
        if repo in prose_categories:
            findings.error("docs-duplicate-row", f"{repo}: duplicate prose row")
        prose_categories[repo] = marker.group(1).split(", ") if marker else []
        cell = line.rsplit("|", 2)[-2].split("<!--", 1)[0]
        visible = re.findall(r"`([a-z_]+)`", cell)
        if sorted(visible) != sorted(prose_categories[repo]):
            findings.error(
                "docs-evidence-categories",
                f"{repo}: visible categories differ from prose marker",
            )
    for row in rows:
        if isinstance(row, dict) and row.get("repo"):
            expected = row.get("evidence_categories")
            actual = prose_categories.get(row["repo"], [])
            if (
                not isinstance(expected, list)
                or not all(isinstance(c, str) for c in expected)
                or sorted(actual) != sorted(expected)
            ):
                findings.error(
                    "docs-evidence-categories",
                    f"{row['repo']}: prose evidence categories differ from JSON",
                )


def check_pin_parity(registry: Dict[str, Any], findings: Findings) -> None:
    upstream = registry.get("upstream")
    upstream = upstream if isinstance(upstream, dict) else {}
    tag, commit = upstream.get("tag"), upstream.get("commit")
    former = former_commits(registry)
    if is_release_tag(tag):
        _require(
            _tag_commit(tag) == commit,
            findings,
            "upstream-tag-commit",
            f"upstream tag {tag!r} does not resolve to declared commit {str(commit)[:10]}",
        )
    for row in registry.get("importers") or []:
        if not isinstance(row, dict):
            continue
        repo, kind, pin = row.get("repo"), row.get("kind"), row.get("pin")
        specs = (row.get("specs") or {}).get("count", 0)
        if kind == "spec":
            _require(
                specs >= 1,
                findings,
                "spec-count",
                f"{repo}: kind 'spec' must carry at least one specification",
            )
        if kind == "pin-only":
            _require(
                specs == 0,
                findings,
                "pin-only-count",
                f"{repo}: kind 'pin-only' must carry no specification (found {specs})",
            )
        if not isinstance(pin, dict):
            continue
        if pin.get("kind") in ("file", "dependency"):
            pinned_tag = pin.get("tag")
            if pinned_tag is None:
                findings.warning(
                    "pin-tag-absent",
                    f"{repo}: pin records a commit but no tag; the tag is the human-readable identity",
                )
            else:
                resolved = _tag_commit(pinned_tag)
                _require(
                    resolved is not None,
                    findings,
                    "pin-tag-unknown",
                    f"{repo}: pin tag {pinned_tag!r} is not a tag in this repository",
                )
                if resolved is not None and pin.get("commit") == former.get(pinned_tag):
                    # Same tree, former commit. An archived row cannot move.
                    if not row.get("archived", False):
                        findings.warning(
                            "pin-commit-former",
                            f"{repo}: pin names the commit {pinned_tag!r} had before "
                            f"the history rewrite; move it to {resolved[:10]}",
                        )
                elif resolved is not None:
                    _require(
                        pin.get("commit") == resolved,
                        findings,
                        "pin-commit",
                        f"{repo}: pin tag {pinned_tag!r} resolves to "
                        f"{resolved[:10]}, not {str(pin.get('commit'))[:10]}",
                    )
        conformance = row.get("conformance")
        if pin.get("kind") != "content-hash":
            hosted = (
                isinstance(conformance, dict)
                and conformance.get("workflow")
                and conformance.get("job")
            )
            local = (
                isinstance(conformance, dict)
                and conformance.get("name")
                and conformance.get("local_arm")
            )
            _require(
                bool(hosted or local),
                findings,
                "conformance-missing",
                f"{repo}: no hosted conformance workflow/job or local arm recorded",
            )


def check_upstream_release(registry: Dict[str, Any], findings: Findings) -> None:
    """Check reviewed release links and the tracked manifest without network access."""
    upstream = registry.get("upstream")
    if not isinstance(upstream, dict) or not is_release_tag(upstream.get("tag")):
        return  # check_schema owns this diagnostic.
    tag = upstream["tag"]
    release_url = f"https://github.com/{UPSTREAM_REPOSITORY}/releases/tag/{tag}"
    _require(
        upstream.get("repository") == UPSTREAM_REPOSITORY,
        findings,
        "upstream-repository",
        f"upstream.repository must name {UPSTREAM_REPOSITORY}",
    )
    _require(
        upstream.get("release_url") == release_url,
        findings,
        "upstream-release-url",
        f"upstream.release_url must be {release_url}",
    )

    manifest = upstream.get("source_manifest")
    if not isinstance(manifest, dict):
        findings.error(
            "upstream-manifest", "upstream.source_manifest must be an object"
        )
        return

    # A manifest issued for a rewritten tag names its commit and is published on
    # the default branch; the original stays byte-identical in the release bundle.
    rewritten = tag in former_commits(registry)
    stem = f"{tag}-{str(upstream.get('commit'))[:8]}" if rewritten else tag
    filename = f"{stem}-source-manifest.json"
    relative_path = f"interop/{filename}"
    path = ROOT / relative_path
    manifest_url = manifest.get("url")
    expected_url = (
        rf"https://raw\.githubusercontent\.com/{re.escape(UPSTREAM_REPOSITORY)}/"
        rf"[0-9a-f]{{40}}/{'interop/' if rewritten else ''}{re.escape(filename)}"
    )
    url_is_immutable = isinstance(manifest_url, str) and bool(
        re.fullmatch(expected_url, manifest_url)
    )
    _require(
        url_is_immutable,
        findings,
        "upstream-manifest-url",
        f"upstream.source_manifest.url must name {filename} at a full commit",
    )
    digest = manifest.get("sha256")
    digest_is_valid = isinstance(digest, str) and bool(
        re.fullmatch(r"[0-9a-f]{64}", digest)
    )
    _require(
        digest_is_valid,
        findings,
        "upstream-manifest-digest",
        "upstream.source_manifest.sha256 must be a lowercase SHA-256 digest",
    )
    if (
        manifest.get("path") != relative_path
        or path.parent.is_symlink()
        or path.is_symlink()
    ):
        findings.error(
            "upstream-manifest-path",
            f"upstream.source_manifest.path must name the regular tracked file {relative_path}",
        )
        return
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relative_path],
            cwd=ROOT,
            capture_output=True,
            timeout=30,
        )
        if tracked.returncode or not path.is_file():
            findings.error(
                "upstream-manifest-path",
                f"{relative_path} is not a regular tracked file",
            )
            return
        raw = path.read_bytes()
    except (OSError, subprocess.TimeoutExpired) as exc:
        findings.error(
            "upstream-manifest-path", f"cannot read tracked {relative_path}: {exc}"
        )
        return

    if digest_is_valid:
        _require(
            hashlib.sha256(raw).hexdigest() == digest,
            findings,
            "upstream-manifest-digest",
            f"{relative_path} bytes differ from upstream.source_manifest.sha256",
        )
    try:
        content = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        findings.error(
            "upstream-manifest-content", f"{relative_path} is not valid JSON: {exc}"
        )
        return
    if not isinstance(content, dict):
        findings.error(
            "upstream-manifest-content", f"{relative_path} must contain an object"
        )
        return
    for field, expected in (
        ("schema", SOURCE_MANIFEST_SCHEMA),
        ("repository", UPSTREAM_REPOSITORY),
        ("commit", upstream.get("commit")),
    ):
        _require(
            content.get(field) == expected,
            findings,
            f"upstream-manifest-{field}",
            f"{relative_path}: embedded {field} must be {expected!r}",
        )

    # Repositories can resolve the release tag in a clone without the separate
    # bundle ref. Bind its reviewed publication URL to the prose record locally.
    prose = PROSE.read_text(encoding="utf-8")
    _require(
        f"]({release_url})" in prose
        and f"](../../{relative_path})" in prose
        and (not url_is_immutable or f"]({manifest_url})" in prose)
        and (not digest_is_valid or f"`{digest}`" in prose),
        findings,
        "upstream-release-docs",
        "downstream README must record the release, manifest links and digest in upstream",
    )


def contract_members(path: Path) -> Set[str]:
    """Return the repositories the contract's marked member table names."""
    text = path.read_text(encoding="utf-8")
    if MEMBERS_START not in text or MEMBERS_END not in text:
        raise ValueError(f"{path}: missing {MEMBERS_START} / {MEMBERS_END} markers")
    block = text.split(MEMBERS_START, 1)[1].split(MEMBERS_END, 1)[0]
    names: Set[str] = set()
    for line in block.splitlines():
        match = _ROW_RE.match(line)
        if match:
            names.add(match.group(1))
    return names


def check_workflow_groups(registry: Dict[str, Any], findings: Findings) -> None:
    """Check each workflow group against the importer rows it claims.

    A group records, for one set of repositories, how each member reaches the
    canonical pin reader. The value is that three separate hand-edited
    artifacts — the contract prose, this JSON, and each member's row — agree:
    a member the contract names but the rows do not know, a pin path that
    drifted from the row, or an ``arm`` that is not the canonical command is
    exactly the divergence this check exists to refuse.
    """
    groups = registry.get("workflow_groups")
    if groups is None:
        return
    if not isinstance(groups, dict) or not groups:
        findings.error("group-shape", "workflow_groups must be a non-empty object")
        return
    rows = {
        row.get("repo"): row
        for row in registry.get("importers") or []
        if isinstance(row, dict)
    }
    for group_id, group in sorted(groups.items()):
        if not isinstance(group, dict):
            findings.error("group-shape", f"{group_id}: must be an object")
            continue
        contract = group.get("contract")
        contract_path: Optional[Path] = None
        if not isinstance(contract, str) or not contract:
            findings.error("group-contract", f"{group_id}: contract is empty")
        else:
            contract_path = ROOT / contract
            if not contract_path.is_file():
                findings.error(
                    "group-contract", f"{group_id}: {contract} does not exist"
                )
                contract_path = None
        members = group.get("members")
        if not isinstance(members, list) or not members:
            findings.error(
                "group-members", f"{group_id}: members must be a non-empty list"
            )
            continue

        seen: Set[str] = set()
        for member in members:
            if not isinstance(member, dict):
                findings.error(
                    "group-member-shape", f"{group_id}: member is not an object"
                )
                continue
            repo = member.get("repo")
            if not isinstance(repo, str) or not repo:
                findings.error("group-member-repo", f"{group_id}: member has no repo")
                continue
            if repo in seen:
                findings.error(
                    "group-member-duplicate", f"{group_id}: {repo} listed twice"
                )
            seen.add(repo)
            row = rows.get(repo)
            role = member.get("role")
            _require(
                role in ("upstream", "importer"),
                findings,
                "group-member-role",
                f"{repo}: role {role!r} not in ('upstream', 'importer')",
            )
            if row is None:
                upstream = (registry.get("upstream") or {}).get("repository") or ""
                if role == "upstream" and repo == upstream.rsplit("/", 1)[-1]:
                    _require(
                        member.get("pin") is None and member.get("pointer") is None,
                        findings,
                        "group-upstream-pin",
                        f"{repo}: the reader's own repository carries no importer pin or pointer",
                    )
                    continue
                findings.error(
                    "group-member-unknown",
                    f"{group_id}: {repo} is not an importer row",
                )
                continue
            install = member.get("install")
            _require(
                install in INSTALL_KINDS,
                findings,
                "group-member-install",
                f"{repo}: install {install!r} not in {INSTALL_KINDS}",
            )
            _require(
                member.get("arm") == CANONICAL_IMPORTER_ARM,
                findings,
                "group-member-arm",
                f"{repo}: arm {member.get('arm')!r} is not the canonical "
                f"{CANONICAL_IMPORTER_ARM!r}",
            )
            if install == "wrapper":
                wrapper = member.get("wrapper")
                _require(
                    isinstance(wrapper, str) and bool(wrapper),
                    findings,
                    "group-member-wrapper",
                    f"{repo}: install 'wrapper' must name the wrapper file",
                )
                _require(
                    isinstance(member.get("reason"), str)
                    and bool(member.get("reason")),
                    findings,
                    "group-member-reason",
                    f"{repo}: install 'wrapper' must record why it cannot call the reader",
                )
            expected_pin = (row.get("pin") or {}).get("path")
            _require(
                member.get("pin") == expected_pin,
                findings,
                "group-member-pin",
                f"{repo}: contract pin {member.get('pin')!r} != row pin {expected_pin!r}",
            )
            hub = member.get("docs_index")
            _require(
                hub is None or hub in DOCS_HUBS,
                findings,
                "group-member-docs",
                f"{repo}: docs_index {hub!r} not in {DOCS_HUBS} or null",
            )
            flat = member.get("docs_flat_index")
            _require(
                flat is None or flat in DOCS_FLAT_INDEXES,
                findings,
                "group-member-flat-index",
                f"{repo}: docs_flat_index {flat!r} not in {DOCS_FLAT_INDEXES} or null",
            )
            manuscript = member.get("manuscript")
            _require(
                manuscript is None
                or (
                    isinstance(manuscript, str)
                    and manuscript.endswith(".py")
                    and "/" in manuscript
                ),
                findings,
                "group-member-manuscript",
                f"{repo}: manuscript {manuscript!r} must be a script path or null",
            )
            gate = member.get("gate")
            _require(
                gate is None or isinstance(gate, str),
                findings,
                "group-member-gate",
                f"{repo}: gate must be a command string or null",
            )

        if contract_path is None:
            continue
        try:
            documented = contract_members(contract_path)
        except (OSError, ValueError) as exc:
            findings.error("group-contract-members", f"{group_id}: {exc}")
            continue
        for missing in sorted(seen - documented):
            findings.error(
                "group-member-undocumented",
                f"{group_id}: {missing} is in the JSON but not the contract table",
            )
        for extra in sorted(documented - seen):
            findings.error(
                "group-member-unregistered",
                f"{group_id}: {extra} is in the contract table but not the JSON",
            )


class GhError(RuntimeError):
    """An origin observation could not be completed."""

    def __init__(self, message: str, reason: str = "transport") -> None:
        super().__init__(message)
        self.reason = reason


class OriginObservation(TypedDict):
    repo: str
    revision: Optional[str]
    reason: Optional[str]
    state: Literal["matched", "drift", "unavailable"]


def _gh(*args: str) -> Optional[str]:
    """Run one ``gh`` call; a failed HTTP observation is unavailable.

    A transient failure (network, 5xx, rate limit, timeout) must not be reported
    as a missing file: it raises :class:`GhError`, and the caller degrades that
    repository to an ``online-unavailable`` warning instead of a false drift
    error.
    """
    try:
        result = subprocess.run(
            ["gh", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GhError("gh could not run (transport)", "transport") from exc
    if result.returncode == 0:
        return result.stdout
    stderr = (result.stderr or "") + (result.stdout or "")
    lower = stderr.lower()
    if (
        args[:2] == ("auth", "status")
        or "401" in lower
        or "authentication" in lower
        or "not logged" in lower
    ):
        reason = "authentication"
    elif "403" in lower or "permission" in lower or "resource not accessible" in lower:
        reason = "permission"
    elif "http " in lower:
        reason = "http"
    else:
        reason = "transport"
    raise GhError(f"gh observation unavailable ({reason})", reason)


def check_online(
    registry: Dict[str, Any], findings: Findings
) -> List[OriginObservation]:
    """Read each public repository at one origin revision and record coverage."""
    observations: List[OriginObservation] = []
    auth_reason = "authentication"
    try:
        authenticated = _gh("auth", "status") is not None
    except GhError as exc:
        auth_reason = exc.reason
        authenticated = False
    if not authenticated:
        findings.warning(
            "online-unavailable",
            "gh is unavailable or unauthenticated; skipped origin re-read",
        )
        return [
            {
                "repo": row["repo"],
                "revision": None,
                "state": "unavailable",
                "reason": auth_reason,
            }
            for row in registry.get("importers", [])
            if isinstance(row, dict)
            and row.get("visibility") == "public"
            and isinstance(row.get("repo"), str)
        ]
    for row in registry.get("importers") or []:
        if isinstance(row, dict) and row.get("visibility") == "private":
            _check_private_row_visibility(row, findings)
            continue
        if not isinstance(row, dict) or row.get("visibility") != "public":
            continue
        repo = row.get("repo")
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
            continue
        revision = None
        reason: Optional[str] = None
        start = len(findings.items)
        state: Literal["matched", "drift", "unavailable"]
        try:
            head = _gh(
                "api",
                "graphql",
                "-f",
                f"query={_ORIGIN_HEAD_QUERY}",
                "-f",
                f"name={repo}",
                "--jq",
                ".data.repository | select(.isPrivate == false) | "
                "[.defaultBranchRef.target.oid, .isArchived] | @tsv",
            )
            readback = re.fullmatch(
                r"([0-9a-f]{40})\t(true|false)", (head or "").strip()
            )
            if readback is None:
                raise GhError(
                    "public default-branch commit and archive status could not be verified"
                )
            revision, archive_state = readback.groups()
            if (archive_state == "true") != row.get("archived", False):
                findings.error(
                    "origin-archive-drift",
                    f"{repo}: origin archived={archive_state}, registry archived={row.get('archived', False)}",
                )
            _check_public_row_online(row, findings, revision)
        except GhError as exc:
            del findings.items[start:]
            reason = exc.reason
            findings.warning("online-unavailable", f"{repo}: {exc}")
            state = "unavailable"
        else:
            state = "drift" if len(findings.items) != start else "matched"
        observations.append(
            {"repo": repo, "revision": revision, "state": state, "reason": reason}
        )
    return observations


def _check_private_row_visibility(row: Dict[str, Any], findings: Findings) -> None:
    """Report a ``private`` row whose repository is public at origin.

    Only the visibility flag is read; a private repository's contents never
    are. An unreadable answer (no access, transport failure) is not drift.
    """
    repo = row.get("repo")
    if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
        return
    try:
        answer = _gh(
            "api",
            "graphql",
            "-f",
            f"query={_ORIGIN_HEAD_QUERY}",
            "-f",
            f"name={repo}",
            "--jq",
            ".data.repository.isPrivate",
        )
    except GhError:
        return
    if (answer or "").strip() == "false":
        findings.error(
            "origin-visibility-drift",
            f"{repo}: registry visibility 'private' but origin is public",
        )


def _unique_json_members(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON member")
    return result


def _check_content_hash_pin(
    repo: str, pin: Dict[str, Any], raw: str, findings: Findings
) -> None:
    """Verify the selected upstream party's revision and Git owner bytes."""
    party = pin.get("party")
    try:
        payload = json.loads(raw, object_pairs_hook=_unique_json_members)
        source = payload[party] if party is not None else payload
    except (KeyError, TypeError, ValueError):
        source = None
    if not isinstance(source, dict):
        findings.error(
            "origin-pin-json",
            f"{repo}: invalid content-hash pin or missing party {party!r}",
        )
        return

    commit = pin.get("commit")
    revisions = [source[key] for key in ("commit", "revision") if key in source]
    if (
        not isinstance(commit, str)
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
        or not revisions
        or any(revision != commit for revision in revisions)
        or source.get("repository", UPSTREAM_REPOSITORY) != UPSTREAM_REPOSITORY
    ):
        findings.error(
            "origin-pin-drift",
            f"{repo}: party {party!r} must name {UPSTREAM_REPOSITORY} at {commit}",
        )
        return

    manifests = [source[key] for key in ("owners", "sha256") if key in source]
    owners = manifests[0] if manifests else None
    if (
        not isinstance(owners, dict)
        or not owners
        or any(manifest != owners for manifest in manifests[1:])
        or any(
            not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            for digest in owners.values()
        )
    ):
        findings.error(
            "origin-owner-manifest", f"{repo}: invalid SHA-256 owner map for {party!r}"
        )
        return

    api = f"repos/{UPSTREAM_REPOSITORY}/git"
    tree = _gh(
        "api",
        f"{api}/trees/{commit}?recursive=1",
        "--jq",
        '{truncated, blobs: [.tree[] | select(.type == "blob" and '
        '(.mode == "100644" or .mode == "100755")) | {key: .path, value: .sha}] | from_entries}',
    )
    try:
        tree_response = json.loads(tree or "null")
        blobs = tree_response["blobs"]
        if tree_response["truncated"] is not False or not isinstance(blobs, dict):
            raise ValueError("incomplete tree")
    except (KeyError, TypeError, ValueError) as exc:
        raise GhError(f"could not read complete upstream tree at {commit}") from exc
    for path, digest in owners.items():
        blob = blobs.get(path)
        if not isinstance(blob, str) or not re.fullmatch(r"[0-9a-f]{40}", blob):
            findings.error(
                "origin-owner-file",
                f"{repo}: {path!r} is not a regular file at {commit}",
            )
            continue
        encoded = _gh(
            "api",
            f"{api}/blobs/{blob}",
            "--jq",
            '. | select(.encoding == "base64" and (.content | type) == "string") | .content',
        )
        try:
            if not encoded:
                raise ValueError("missing blob response")
            data = base64.b64decode("".join(encoded.split()), validate=True)
        except ValueError as exc:
            raise GhError(f"could not read upstream blob {blob}") from exc
        if hashlib.sha256(data).hexdigest() != digest:
            findings.error(
                "origin-owner-digest",
                f"{repo}: SHA-256 mismatch for {path!r} at {commit}",
            )


def _check_declared_spec_count(
    row: Dict[str, Any], payload: Dict[str, Any], findings: Findings
) -> None:
    """Compare explicit input selection only. Discovery belongs to the reader."""
    if "spec_files" not in payload:
        return
    paths = payload["spec_files"]
    if isinstance(paths, str):
        paths = [paths]
    repo = row.get("repo")
    if (
        not isinstance(paths, list)
        or any(not isinstance(path, str) or not path.strip() for path in paths)
        or len(set(paths)) != len(paths)
    ):
        findings.error("origin-spec-files", f"{repo}: invalid or duplicate spec_files")
        return
    declared = (row.get("specs") or {}).get("count")
    if paths and declared is not None and len(paths) != declared:
        findings.error(
            "origin-spec-count",
            f"{repo}: pin selects {len(paths)} specifications, registry says {declared}",
        )


def _check_public_row_online(
    row: Dict[str, Any], findings: Findings, revision: str
) -> None:
    """Compare one public row's pin, conformance job and pointer with origin."""
    repo, pin = str(row.get("repo")), row.get("pin")
    full = f"ActiveInferenceInstitute/{repo}"
    if isinstance(pin, dict) and pin.get("path"):
        raw = _gh(
            "api",
            f"repos/{full}/contents/{pin['path']}?ref={revision}",
            "-H",
            "Accept: application/vnd.github.raw",
        )
        if raw is None:
            findings.error(
                "origin-pin", f"{repo}: {pin['path']} not found at {revision}"
            )
        elif pin.get("kind") == "content-hash":
            _check_content_hash_pin(repo, pin, raw, findings)
        elif pin.get("kind") == "dependency":
            # A dependency pin is a declaration inside a build file, not a
            # JSON document: the revision must appear in the file's text.
            if pin.get("commit") and pin["commit"] not in raw:
                findings.error(
                    "origin-pin-drift",
                    f"{repo}: {pin['path']} does not name {str(pin.get('commit'))[:10]} at origin",
                )
        else:
            try:
                payload = json.loads(raw, object_pairs_hook=_unique_json_members)
                if not isinstance(payload, dict):
                    raise ValueError("expected an object")
            except ValueError:
                findings.error(
                    "origin-pin-json",
                    f"{repo}: {pin['path']} is not a unique-key JSON object at origin",
                )
            else:
                if pin.get("kind") == "file":
                    _check_declared_spec_count(row, payload, findings)
                    commit = payload.get("commit") or payload.get("revision")
                    tag = payload.get("tag") or payload.get("release")
                    if commit != pin.get("commit"):
                        findings.error(
                            "origin-pin-drift",
                            f"{repo}: origin pin commit {str(commit)[:10]} != registry {str(pin.get('commit'))[:10]}",
                        )
                    if tag != pin.get("tag"):
                        findings.error(
                            "origin-pin-drift",
                            f"{repo}: origin pin tag {tag!r} != registry {pin.get('tag')!r}",
                        )
    conformance = row.get("conformance")
    if isinstance(conformance, dict) and conformance.get("workflow"):
        raw = _gh(
            "api",
            f"repos/{full}/contents/{conformance['workflow']}?ref={revision}",
            "-H",
            "Accept: application/vnd.github.raw",
        )
        if raw is None:
            findings.error(
                "origin-workflow",
                f"{repo}: {conformance['workflow']} not found at origin",
            )
        elif conformance.get("job") and f"  {conformance['job']}:" not in raw:
            findings.error(
                "origin-job",
                f"{repo}: job {conformance['job']!r} not declared in {conformance['workflow']}",
            )
    if conformance:
        pointer = _gh(
            "api",
            f"repos/{full}/contents/.github/GNN.md?ref={revision}",
            "-H",
            "Accept: application/vnd.github.raw",
        )
        if pointer is None:
            findings.error(
                "origin-pointer",
                f"{repo}: .github/GNN.md not found at {revision}",
            )


def _valid_local_reader_report(report: Any, returncode: int) -> bool:
    """Require a well-formed child verdict consistent with its error findings."""
    if (
        not isinstance(report, dict)
        or returncode not in (0, 1)
        or report.get("ok") is not (returncode == 0)
        or not isinstance(report.get("findings"), list)
        or not isinstance(report.get("specs"), dict)
        or type(report["specs"].get("count")) is not int
        or any(
            not isinstance(item, dict)
            or item.get("level") not in ("error", "warning")
            or not isinstance(item.get("code"), str)
            or not isinstance(item.get("message"), str)
            for item in report["findings"]
        )
    ):
        return False
    has_errors = any(item["level"] == "error" for item in report["findings"])
    return report["ok"] is (not has_errors)


def check_local_repo(
    registry: Dict[str, Any],
    name: str,
    path: Path,
    findings: Findings,
    *,
    importer_python: Optional[Path] = None,
    source_manifest: Optional[Path] = None,
    source_manifest_sha256: Optional[str] = None,
    package_root: Optional[Path] = None,
    origin_mode: str = "installed",
) -> None:
    """Check the member's own pin in a fresh, independently admitted runtime."""
    rows = {
        row.get("repo"): row
        for row in registry.get("importers") or []
        if isinstance(row, dict)
    }
    row = rows.get(name)
    if row is None:
        findings.error("local-unknown", f"{name}: not in the registry")
        return
    if source_manifest is None or source_manifest_sha256 is None:
        findings.error(
            "local-source-manifest-required",
            f"{name}: local validation requires an independently trusted manifest and digest",
        )
        return
    if origin_mode == "source" and package_root is None:
        findings.error(
            "local-package-root-required", f"{name}: source mode needs a package root"
        )
        return
    pin = row.get("pin") or {}
    command = [
        str(importer_python or sys.executable),
        "-I",
        "-B",
        "-c",
        _BOOTSTRAP_RUNNER,
        str(BOOTSTRAP),
        BOOTSTRAP_SHA256,
        "check",
        "--repo",
        str(path.resolve()),
        "--json",
        "--source-manifest",
        str(source_manifest.resolve()),
        "--source-manifest-sha256",
        source_manifest_sha256,
        "--origin-mode",
        origin_mode,
    ]
    if pin.get("kind") in ("file", "dependency"):
        for flag, key in (("--expected-commit", "commit"), ("--expected-tag", "tag")):
            if pin.get(key) is not None:
                command.extend((flag, str(pin[key])))
    if pin.get("kind") is None:
        command.append("--allow-missing-pin")
    if pin.get("path"):
        command.extend(("--pin", str(pin["path"])))
    if pin.get("party"):
        command.extend(("--pin-party", str(pin["party"])))
    if package_root is not None:
        command.extend(("--package-root", str(package_root.resolve())))
    try:
        completed = subprocess.run(
            command, capture_output=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        findings.error("local-reader-failed", f"{name}: bootstrap failed: {exc}")
        return
    try:
        report = json.loads(completed.stdout)
    except (UnicodeError, ValueError) as exc:
        stderr = completed.stderr.decode("utf-8", "replace").strip()
        findings.error(
            "local-reader-output",
            f"{name}: bootstrap exit {completed.returncode}, invalid JSON: {exc}; {stderr}",
        )
        return
    if not _valid_local_reader_report(report, completed.returncode):
        findings.error("local-reader-output", f"{name}: invalid bootstrap report")
        return
    if (
        report["ok"]
        and report["specs"]["count"] > 0
        and report.get("qualified") is not True
    ):
        findings.error(
            "local-reader-unqualified", f"{name}: no finalized source verdict"
        )
        return
    for item in report["findings"]:
        if item["level"] == "error":
            findings.error(f"local-{item['code']}", f"{name}: {item['message']}")
        else:
            findings.warning(f"local-{item['code']}", f"{name}: {item['message']}")
    declared = (row.get("specs") or {}).get("count")
    if declared is not None and report["specs"]["count"] != declared:
        findings.error(
            "local-spec-count",
            f"{name}: checkout carries {report['specs']['count']} specifications, registry says {declared}",
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    parser.add_argument(
        "--strict", action="store_true", help="fail on warnings as well as errors"
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="re-read every public repository at origin",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="also check this local importer checkout",
    )
    parser.add_argument(
        "--name", default=None, help="registry name of the --repo checkout"
    )
    parser.add_argument(
        "--importer-python",
        type=Path,
        default=None,
        help="prepared target interpreter for --repo (default: this interpreter)",
    )
    parser.add_argument("--source-manifest", type=Path, default=None)
    parser.add_argument("--source-manifest-sha256", default=None)
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument(
        "--origin-mode", choices=("installed", "source"), default="installed"
    )
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    args = parser.parse_args(argv)

    findings = Findings()
    try:
        registry = load_registry()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"importer registry: {exc}", file=sys.stderr)
        return 1

    check_schema(registry, findings)
    check_rewritten_tags(registry, findings)
    check_docs_parity(registry, findings)
    check_pin_parity(registry, findings)
    check_upstream_release(registry, findings)
    check_workflow_groups(registry, findings)
    observations = check_online(registry, findings) if args.online else None
    if args.repo is not None:
        if not args.name:
            findings.error("local-name", "--repo requires --name")
        else:
            check_local_repo(
                registry,
                args.name,
                args.repo,
                findings,
                importer_python=args.importer_python,
                source_manifest=args.source_manifest,
                source_manifest_sha256=args.source_manifest_sha256,
                package_root=args.package_root,
                origin_mode=args.origin_mode,
            )

    failed = findings.failed or (
        args.strict and any(i["level"] == "warning" for i in findings.items)
    )
    unavailable = observations is not None and any(
        o["state"] == "unavailable" for o in observations
    )
    status = "failed" if failed else "unavailable" if unavailable else "passed"
    if args.json:
        report: Dict[str, Any] = {
            "ok": status == "passed",
            "status": status,
            "findings": findings.items,
        }
        if observations is not None:
            report["observations"] = observations
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        rows = len(registry.get("importers") or [])
        upstream = registry.get("upstream")
        tag = upstream.get("tag") if isinstance(upstream, dict) else None
        print(f"importer registry: {rows} repositories, upstream {tag}")
        pins = [row.get("pin") or {} for row in registry.get("importers") or []]
        canonical = sum(1 for pin in pins if pin.get("schema") == "gnn-importer-pin/v1")
        declared = sum(1 for pin in pins if pin.get("kind") in ("file", "dependency"))
        print(
            f"  pin schema: {canonical} of {declared} pins declare gnn-importer-pin/v1"
        )
        groups = registry.get("workflow_groups") or {}
        for group_id, group in sorted(groups.items()):
            members = (group or {}).get("members") or []
            direct = sum(1 for m in members if m.get("install") == "direct")
            print(
                f"  group {group_id}: {len(members)} members, {direct} call the reader directly"
            )
        for item in findings.items:
            print(f"  [{item['level']}] {item['code']}: {item['message']}")
        print("  verdict: " + status)
    return 1 if failed else 2 if unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
