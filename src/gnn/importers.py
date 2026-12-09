"""Downstream importer conformance: read a repository's GNN pin, validate its specs.

A repository that applies Generalized Notation Notation records which upstream
revision it consumes in a pin file, and keeps one or more ``*.gnn.md``
specifications that must parse under that revision. Every importer used to
carry its own script for this; the shapes drifted (``commit`` vs ``revision``,
``tag`` vs ``release``, four different file locations), so nothing could check
the estate as a whole.

This module is the single reader for those pins. It accepts the shapes that
exist, normalizes them to :class:`ImporterPin`, and can validate specifications
with the current installed parser. Matching pin metadata does not authenticate
the installed source revision. A pin-bound source verdict requires the separate,
independently reviewed pre-import bootstrap and complete manifest described in
``docs/development/interop.md``.

Canonical pin (``schema``: :data:`PIN_SCHEMA`)::

    {
      "schema": "gnn-importer-pin/v1",
      "repository": "ActiveInferenceInstitute/Generalized_Notation_Notation",
      "tag": "v5.0.3",
      "commit": "8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1",
      "recorded": "2026-11-12",
      "spec_files": ["models/gridworld_3x3.gnn.md"]
    }

Earlier shapes are read, never rewritten: ``revision`` is accepted for
``commit``, ``release`` for ``tag``, ``repository`` may be an ``org/name`` or a
URL, and ``spec_files`` is optional (absent means "discover ``*.gnn.md``").

Two shapes need a hint from the caller:

* **A two-party custody pin.** ``fep_formal`` records ``fep_lean`` and ``gnn``
  as separate sub-objects of ``specs/gnn-bridge-w2-source-custody/source-pin.json``
  with per-file SHA-256 owners instead of a release tag. ``--pin`` names the
  file and ``--pin-party gnn`` names the sub-record; the reader normalizes it
  to the same :class:`ImporterPin`.
* **A dependency pin.** A repository with no pin file may pin GNN as a
  package dependency in ``pyproject.toml``: a ``[tool.uv.sources]`` or
  ``[tool.poetry.dependencies]`` git table, or a PEP 508
  ``name @ git+https://github.com/...@<commit>`` requirement. The reader
  normalizes it to an :class:`ImporterPin` with ``kind == "dependency"`` and
  no tag (a dependency records a revision, not a release); a pin file, when
  one exists, still wins, and a dependency that disagrees with it is a
  ``pin-conflict``.
* **A differently directed pair pin.** The upstream GNN checkout pins its
  downstreams in ``.github/gnn-pair.json``; discovery would read that as a GNN
  pin and report a fork. ``--pin`` is how a caller with a non-conventional pin
  states which file it means.

``--require-pointer`` additionally checks ``.github/GNN.md``: the pointer must
name the pin file, the pinned revision and — when given — the conformance
workflow and job key. It is opt-in because a repository adopts it deliberately,
in the same change that writes the pointer.

Usage::

    python -m gnn.importers check --repo . --json
    python -m gnn.importers check --repo . --typecheck
    python -m gnn.importers check --repo . --expected-commit 8f293d9b...
    python -m gnn.importers check --repo . --require-pointer \
        --workflow .github/workflows/ci.yml --job gnn-conformance
    python -m gnn.importers check --repo . \
        --pin specs/gnn-bridge-w2-source-custody/source-pin.json --pin-party gnn
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

__all__ = [
    "IMPORTER_VARIABLES_SCHEMA",
    "PIN_SCHEMA",
    "POINTER_PATH",
    "ImporterPin",
    "SUPPORTED_SPEC_VERSIONS",
    "PinError",
    "check_importer",
    "check_pointer",
    "declared_spec_version",
    "discover_specs",
    "find_pin",
    "importer_variables",
    "main",
    "normalize_repository",
    "read_dependency_pin",
    "read_pin",
]

#: Schema identifier a canonical importer pin declares.
PIN_SCHEMA = "gnn-importer-pin/v1"

#: The upstream a pin is expected to name. A pin that names a fork is a real
#: finding: the consumer is tracking code this distribution does not publish.
UPSTREAM_REPOSITORY = "ActiveInferenceInstitute/Generalized_Notation_Notation"

#: Pin locations in precedence order. The first file that exists wins; the
#: order is canonical-location-first so a repository that adopts
#: ``.github/gnn-pin.json`` keeps one reader even if an older file remains.
PIN_CANDIDATES: Tuple[str, ...] = (
    ".github/gnn-pin.json",
    "specs/gnn-pin.json",
    "gnn/upstream.json",
    "models/gnn-pin.json",
    "models/gnn.pin.json",
    "NHIM/gnn-pin.json",
    ".github/gnn-pair.json",
)

#: Where a repository without a pin file may pin GNN as a package dependency.
DEPENDENCY_PIN_PATH = "pyproject.toml"

#: A PEP 508 direct reference to a git source: ``name @ git+<url>@<ref>``.
_PEP508_GIT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*@\s*"
    r"git\+(?P<url>[^\s;#]+)"
)

#: The human-readable pointer every importer publishes beside its pin. It
#: records what the conformance job parses, so a reader can reach the pin, the
#: revision and the job from one file instead of reconstructing them from a
#: workflow definition.
POINTER_PATH = ".github/GNN.md"

#: Specification versions ``## GNNVersionAndFlags`` may declare, as the syntax
#: reference lists them (``docs/gnn/gnn_syntax.md``). Any other declared
#: version is reported as a ``spec-version-unknown`` warning.
SUPPORTED_SPEC_VERSIONS = frozenset({"1", "1.0", "1.1"})

_VERSION_SECTION = re.compile(r"^##[ \t]+GNNVersionAndFlags[ \t]*$", re.MULTILINE)
_DECLARED_VERSION = re.compile(r"GNN\s+v(\d+(?:\.\d+)*)\b", re.IGNORECASE)

#: Directories never searched for specifications.
SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "dist",
        "build",
        "site-packages",
        "output",
        "cache",
        "tmp",
    }
)


class PinError(ValueError):
    """A pin file exists but does not record a usable upstream revision."""


@dataclass(frozen=True)
class ImporterPin:
    """A normalized importer pin.

    ``commit`` is the only required identity: a tag can move, a commit cannot.
    ``schema`` and ``recorded`` are ``None`` for pins that predate the
    canonical schema; :func:`check_importer` reports that as a finding rather
    than failing, so an importer can adopt the schema deliberately.
    """

    path: Path
    commit: str
    tag: Optional[str] = None
    repository: Optional[str] = None
    schema: Optional[str] = None
    recorded: Optional[str] = None
    spec_files: Tuple[str, ...] = ()
    #: Sub-record this pin was read from, for a two-party custody pin that
    #: nests one object per repository (``fep_formal`` records ``fep_lean`` and
    #: ``gnn`` in one file). ``None`` for the ordinary flat pin.
    party: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    #: ``"file"`` for a pin file, ``"dependency"`` for a ``pyproject.toml``
    #: git dependency (see :func:`read_dependency_pin`).
    kind: str = "file"


def _normalize_repository(value: Any, *, allow_bare: bool) -> Optional[str]:
    """Parse an exact repository identity; installed origins require a real URL."""
    if not isinstance(value, str) or any(
        ord(char) < 32 or ord(char) == 127 for char in value
    ):
        return None
    text = value.strip() if allow_bare else value
    if not text or any(char.isspace() for char in text) or "\\" in text:
        return None
    if "?" in text or "#" in text:
        return None
    if text.startswith("git@"):
        authority, separator, path = text.partition(":")
        if not separator or authority[4:].lower() != "github.com":
            return None
    elif "://" in text or text.startswith("//"):
        try:
            parsed = urlsplit(text)
            if parsed.hostname != "github.com" or ":" in parsed.netloc:
                return None
            if parsed.scheme in ("http", "https"):
                if parsed.username is not None or parsed.password is not None:
                    return None
            elif parsed.scheme == "ssh":
                if parsed.username != "git" or parsed.password is not None:
                    return None
            else:
                return None
            if not parsed.path.startswith("/"):
                return None
            path = parsed.path[1:]
        except ValueError:
            return None
    elif allow_bare:
        path = text
    else:
        return None
    if path.endswith("/"):
        path = path[:-1]
    if path.endswith(".git"):
        path = path[:-4]
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", path) is None:
        return None
    if any(part in (".", "..") for part in path.split("/")):
        return None
    return path


def normalize_repository(value: Any) -> Optional[str]:
    """Normalize a bare pin identity or a structurally valid GitHub URL."""
    return _normalize_repository(value, allow_bare=True)


def find_pin(repo_root: Path) -> Optional[Path]:
    """Return the first pin file that exists under ``repo_root``."""
    for relative in PIN_CANDIDATES:
        candidate = repo_root / relative
        if candidate.is_file():
            return candidate
    return None


def _json_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member {key!r}")
        result[key] = value
    return result


def _relative_source_name(value: Any) -> str:
    """Admit a canonical portable filename, never a repository escape."""
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or ":" in value
        or "\0" in value
    ):
        raise PinError(f"unsafe relative source path {value!r}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(part in (".", "..") for part in value.split("/"))
        or str(path) != value
    ):
        raise PinError(f"unsafe relative source path {value!r}")
    return value


def _pin_record(pin: ImporterPin) -> Dict[str, Any]:
    source = pin.raw.get(pin.party) if pin.party is not None else pin.raw
    if not isinstance(source, dict):
        raise PinError("pin sub-record is not an object")
    return source


def read_pin(path: Path, *, party: Optional[str] = None) -> ImporterPin:
    """Read and normalize one pin file.

    Args:
        path: The pin file.
        party: Sub-record to read, for a custody pin that nests one object per
            repository. ``None`` reads the file as a flat pin.

    Raises:
        PinError: the file is not JSON, records no commit/revision, or the
            requested ``party`` sub-record is absent.
    """
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_json_object
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise PinError(f"{path}: not readable JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise PinError(f"{path}: pin must be a JSON object")

    source = payload
    if party is not None:
        nested = payload.get(party)
        if not isinstance(nested, dict):
            raise PinError(
                f"{path}: records no {party!r} sub-record "
                f"(file names {sorted(payload)})"
            )
        source = nested

    commit = source.get("commit") or source.get("revision")
    if not isinstance(commit, str) or not commit.strip():
        raise PinError(f"{path}: pin records no commit/revision")
    if source.get("commit") and source.get("revision"):
        if source["commit"] != source["revision"]:
            raise PinError(f"{path}: commit and revision disagree")
    tag = source.get("tag") or source.get("release")
    if source.get("tag") and source.get("release"):
        if source["tag"] != source["release"]:
            raise PinError(f"{path}: tag and release disagree")
    repository = normalize_repository(source.get("repository"))
    if source.get("repository") is not None and repository is None:
        raise PinError(f"{path}: repository is not a usable repository identity")
    spec_files = source.get("spec_files", [])
    if isinstance(spec_files, str):
        spec_files = [spec_files]
    if not isinstance(spec_files, list):
        raise PinError(f"{path}: spec_files must be a string or list of strings")
    spec_files = [_relative_source_name(item) for item in spec_files]
    if len(set(spec_files)) != len(spec_files):
        raise PinError(f"{path}: spec_files contains duplicate paths")
    parser_files = source.get("parser_files", {})
    if not isinstance(parser_files, dict):
        raise PinError(f"{path}: parser_files must be an object of SHA-256 hashes")
    for relative, digest in parser_files.items():
        _relative_source_name(relative)
        # The original NHIM pin also binds the exact published syntax reference.
        # This is a metadata receipt, distinct from a package origin manifest.
        if relative != "docs/gnn/gnn_syntax.md" and not relative.startswith(
            ("src/gnn/", "gnn/")
        ):
            raise PinError(
                f"{path}: parser file is outside the GNN package: {relative}"
            )
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise PinError(f"{path}: invalid parser SHA-256 for {relative}")
    return ImporterPin(
        path=path,
        commit=commit.strip(),
        tag=tag.strip() if isinstance(tag, str) and tag.strip() else None,
        repository=repository,
        schema=source.get("schema") if isinstance(source.get("schema"), str) else None,
        recorded=source.get("recorded")
        if isinstance(source.get("recorded"), str)
        else None,
        spec_files=tuple(spec_files),
        party=party,
        raw=payload,
    )


def _git_source(
    url: Any, ref: Any, where: str, path: Path
) -> Optional[Tuple[str, str]]:
    """Return ``(repository, rev)`` when a git source names the GNN upstream."""
    repository = normalize_repository(url)
    if repository != UPSTREAM_REPOSITORY:
        return None
    if not isinstance(ref, str) or not ref.strip():
        raise PinError(
            f"{path}: {where} names {UPSTREAM_REPOSITORY} without a commit rev "
            "(a branch or tag can move; pin the 40-character commit)"
        )
    return repository, ref.strip()


def _table_source(table: Any, where: str, path: Path) -> Optional[Tuple[str, str]]:
    if not isinstance(table, dict) or "git" not in table:
        return None
    if table.get("rev") is None and (table.get("branch") or table.get("tag")):
        return _git_source(table["git"], None, where, path)
    return _git_source(table["git"], table.get("rev"), where, path)


def _pep508_source(
    requirement: Any, where: str, path: Path
) -> Optional[Tuple[str, str]]:
    if not isinstance(requirement, str):
        return None
    match = _PEP508_GIT.match(requirement)
    if match is None:
        return None
    # The ref follows the last path segment: ``.../Repo.git@<ref>``.
    head, slash, last = match.group("url").rpartition("/")
    name, _, ref = last.partition("@")
    return _git_source(head + slash + name, ref or None, where, path)


def _toml_table(parent: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = parent.get(key)
    return value if isinstance(value, dict) else {}


def read_dependency_pin(path: Path) -> Optional[ImporterPin]:
    """Read a GNN git dependency from ``pyproject.toml`` as an importer pin.

    Looks in ``[tool.uv.sources]``, ``[tool.poetry.dependencies]`` (and Poetry
    groups) and PEP 508 requirements in ``[project]`` dependencies, optional
    dependencies and ``[dependency-groups]``. Returns ``None`` when no source
    names the GNN upstream. An optional ``[tool.gnn] spec_files`` names the
    specifications, with the same rules as a pin file's ``spec_files``.

    Raises:
        PinError: the file is not TOML, a GNN source records no ``rev``
            (branch- or tag-only), or two sources record different revisions.
    """
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise PinError(f"{path}: not readable TOML ({exc})") from exc

    found: List[Tuple[str, str, str]] = []

    def add(source: Optional[Tuple[str, str]], where: str) -> None:
        if source is not None:
            found.append((where, source[0], source[1]))

    tool = _toml_table(payload, "tool")
    uv_sources = _toml_table(_toml_table(tool, "uv"), "sources")
    if uv_sources:
        for name, table in uv_sources.items():
            entries = table if isinstance(table, list) else [table]
            for entry in entries:
                where = f"[tool.uv.sources] {name}"
                add(_table_source(entry, where, path), where)
    poetry = _toml_table(tool, "poetry")
    poetry_tables = [("[tool.poetry.dependencies]", poetry.get("dependencies"))]
    groups = poetry.get("group")
    if isinstance(groups, dict):
        for group, body in groups.items():
            if isinstance(body, dict):
                poetry_tables.append(
                    (
                        f"[tool.poetry.group.{group}.dependencies]",
                        body.get("dependencies"),
                    )
                )
    for label, table in poetry_tables:
        if isinstance(table, dict):
            for name, entry in table.items():
                where = f"{label} {name}"
                add(_table_source(entry, where, path), where)
    project = _toml_table(payload, "project")
    requirement_lists: List[Tuple[str, Any]] = [
        ("[project] dependencies", project.get("dependencies"))
    ]
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        requirement_lists.extend(
            (f"[project.optional-dependencies] {extra}", items)
            for extra, items in optional.items()
        )
    dependency_groups = payload.get("dependency-groups")
    if isinstance(dependency_groups, dict):
        requirement_lists.extend(
            (f"[dependency-groups] {group}", items)
            for group, items in dependency_groups.items()
        )
    for where, items in requirement_lists:
        if isinstance(items, list):
            for item in items:
                add(_pep508_source(item, where, path), where)

    if not found:
        return None
    revisions = sorted({rev for _, _, rev in found})
    if len(revisions) > 1:
        raise PinError(
            f"{path}: GNN dependency sources disagree: "
            + "; ".join(f"{where} = {rev}" for where, _, rev in found)
        )
    raw: Dict[str, Any] = {"dependency_sources": [where for where, _, _ in found]}
    gnn_table = _toml_table(tool, "gnn")
    spec_files: List[str] = []
    if "spec_files" in gnn_table:
        declared = gnn_table["spec_files"]
        if isinstance(declared, str):
            declared = [declared]
        if not isinstance(declared, list):
            raise PinError(
                f"{path}: [tool.gnn] spec_files must be a string or list of strings"
            )
        spec_files = [_relative_source_name(item) for item in declared]
        if len(set(spec_files)) != len(spec_files):
            raise PinError(f"{path}: [tool.gnn] spec_files contains duplicate paths")
        raw["spec_files"] = spec_files
    return ImporterPin(
        path=path,
        commit=revisions[0],
        repository=found[0][1],
        spec_files=tuple(spec_files),
        raw=raw,
        kind="dependency",
    )


def _contained_spec(repo_root: Path, relative: str) -> Path:
    relative = _relative_source_name(relative)
    candidate = repo_root / relative
    current = repo_root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink():
            raise PinError(f"specification path contains a symlink: {relative}")
    try:
        candidate.resolve().relative_to(repo_root.resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise PinError(
            f"specification path escapes its repository: {relative}"
        ) from exc
    return candidate


def _walk_specs(repo_root: Path) -> Iterable[Path]:
    def fail(error: OSError) -> None:
        raise PinError(f"cannot discover specifications: {error}") from error

    for directory, directories, filenames in os.walk(repo_root, onerror=fail):
        directories[:] = sorted(
            name
            for name in directories
            if name not in SKIP_DIRS and not (Path(directory) / name).is_symlink()
        )
        for name in sorted(filenames):
            if name.endswith(".gnn.md"):
                path = Path(directory) / name
                yield _contained_spec(repo_root, path.relative_to(repo_root).as_posix())


def discover_specs(repo_root: Path, pin: Optional[ImporterPin] = None) -> List[Path]:
    """Admit declared or discovered repository-local specification paths.

    Explicit ``spec_files: []`` is authoritative; only an absent declaration
    enables discovery. Symlinks and noncanonical/outside paths raise PinError
    before any specification content is read.
    """
    repo_root = repo_root.resolve()
    if pin is not None and (pin.spec_files or "spec_files" in _pin_record(pin)):
        return [_contained_spec(repo_root, relative) for relative in pin.spec_files]
    return sorted(_walk_specs(repo_root))


def declared_spec_version(text: str) -> Optional[str]:
    """Return the version ``## GNNVersionAndFlags`` declares, if any.

    The first non-blank, non-comment line of the section is read; it starts
    with ``GNN v<version>`` and may carry flags after it.
    """
    section = _VERSION_SECTION.search(text)
    if section is None:
        return None
    for line in text[section.end() :].splitlines():
        line = line.strip()
        if line.startswith("## "):
            return None
        if not line or line.startswith("#"):
            continue
        match = _DECLARED_VERSION.match(line)
        return match.group(1) if match else None
    return None


def _validate_spec(path: Path) -> List[str]:
    """Validate one specification with the installed parser; return errors."""
    from gnn.parsers.basic import validate_gnn_syntax

    try:
        is_valid, errors = validate_gnn_syntax(path)
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
    ) as exc:
        # A document from another repository is untrusted input: a validator
        # failure on it is a finding about that document, not a crash here.
        return [f"validator raised {type(exc).__name__}: {exc}"]
    if is_valid:
        return []
    return [str(error) for error in errors] or ["invalid specification"]


def _typecheck_spec(path: Path) -> List[str]:
    """Run GNN's type checker on one specification; return its errors."""
    from gnn.type_checker import GNNTypeChecker

    try:
        content = path.read_text(encoding="utf-8")
        result = GNNTypeChecker().validate_content(content, source_name=path.name)
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
    ) as exc:
        return [f"type checker raised {type(exc).__name__}: {exc}"]
    if result.get("valid") is True:
        return []
    return sorted(str(error) for error in result.get("errors") or []) or [
        "type check failed"
    ]


def _relative(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root`` when it is inside it, else the name."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def check_pointer(
    repo_root: Path,
    pin: ImporterPin,
    *,
    workflow: Optional[str] = None,
    job: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Check the importer's ``.github/GNN.md`` pointer against its pin.

    The pointer is what a human reads and what the estate's online re-read
    looks for; a pointer that names a different pin, revision or job is a
    finding, not a documentation preference. Every check is textual: the
    pointer is prose, so the reader asks whether the facts appear, not whether
    the file has a schema.
    """
    findings: List[Dict[str, str]] = []
    path = repo_root / POINTER_PATH
    if not path.is_file():
        return [
            {
                "level": "error",
                "code": "pointer-missing",
                "message": f"{POINTER_PATH} is absent; it must name {_relative(pin.path, repo_root)}, "
                f"{pin.commit[:12]} and the conformance job",
            }
        ]
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [
            {
                "level": "error",
                "code": "pointer-unreadable",
                "message": f"{POINTER_PATH} is not readable text ({exc})",
            }
        ]

    pin_name = _relative(pin.path, repo_root)
    local_links = (
        unquote(match.group(1) or match.group(2))
        for match in re.finditer(r"\]\(\s*(?:<([^<>\n]+)>|([^\s)]+))", text)
    )
    linked_pin = any(
        not link.startswith("/")
        and ":" not in link
        and "\\" not in link
        and posixpath.normpath(posixpath.join(".github", link)) == pin_name
        for link in local_links
    )
    if pin_name not in text and not linked_pin:
        findings.append(
            {
                "level": "error",
                "code": "pointer-pin-unnamed",
                "message": f"{POINTER_PATH} does not name the pin file {pin_name}",
            }
        )
    if pin.commit not in text and pin.commit[:12] not in text:
        findings.append(
            {
                "level": "error",
                "code": "pointer-revision-unnamed",
                "message": f"{POINTER_PATH} does not name the pinned revision {pin.commit[:12]}",
            }
        )
    if workflow and Path(workflow).name not in text:
        findings.append(
            {
                "level": "error",
                "code": "pointer-workflow-unnamed",
                "message": f"{POINTER_PATH} does not name the workflow {workflow}",
            }
        )
    if job and job not in text:
        findings.append(
            {
                "level": "error",
                "code": "pointer-job-unnamed",
                "message": f"{POINTER_PATH} does not name the job key {job}",
            }
        )
    return findings


#: Schema identifier for the GNN-derived subset of a manuscript variable map.
IMPORTER_VARIABLES_SCHEMA = "gnn-importer-variables/v1"


def importer_variables(
    pin: ImporterPin,
    *,
    repo_root: Path,
    job: Optional[str] = None,
    job_name: Optional[str] = None,
) -> Dict[str, str]:
    """Return the GNN-derived manuscript variables for one importer.

    A repository whose manuscript states which GNN release it consumes needs
    the same seven facts this reader already normalizes. Producing them here
    means the prose and the conformance job cannot disagree about the pin, and
    a consumer does not re-read the JSON in its own variable script.

    ``gnn_job_key`` and ``gnn_job_name`` are the conformance job the registry
    row records; a caller that has them passes them, because the reader does
    not parse workflow YAML.
    """
    return {
        "schema": IMPORTER_VARIABLES_SCHEMA,
        "gnn_pin_path": _relative(pin.path, repo_root),
        "gnn_pin_schema": pin.schema or "",
        "gnn_repository": pin.repository or "",
        "gnn_tag": pin.tag or "",
        "gnn_commit": pin.commit,
        "gnn_job_key": job or "",
        "gnn_job_name": job_name or "",
    }


def _record_pin(report: Dict[str, Any], pin: ImporterPin, repo_root: Path) -> None:
    report["pin"] = {
        "path": _relative(pin.path, repo_root),
        "kind": pin.kind,
        "party": pin.party,
        "commit": pin.commit,
        "tag": pin.tag,
        "repository": pin.repository,
        "schema": pin.schema,
        "recorded": pin.recorded,
        "spec_files": list(pin.spec_files),
    }


def _check_pin_identity(
    pin: ImporterPin,
    findings: List[Dict[str, str]],
    expected_commit: Optional[str],
    expected_tag: Optional[str],
    expected_repository: Optional[str],
) -> None:
    """Compare a pin's revision, tag and repository with the expected ones.

    A dependency pin records no tag; an expected tag is satisfied when the
    expected commit is also given and matches (the caller binds the tag).
    """
    if not re.fullmatch(r"[0-9a-f]{40}", pin.commit):
        findings.append(
            {
                "level": "error",
                "code": "pin-commit-shape",
                "message": f"pin records {pin.commit!r}, which is not a 40-character commit id",
            }
        )
    if pin.kind == "file" and pin.schema != PIN_SCHEMA:
        findings.append(
            {
                "level": "warning",
                "code": "pin-schema-unversioned",
                "message": f"pin declares schema {pin.schema!r}, not {PIN_SCHEMA!r}",
            }
        )
    if expected_commit and pin.commit != expected_commit:
        findings.append(
            {
                "level": "error",
                "code": "pin-commit-mismatch",
                "message": f"pin records {pin.commit}, expected {expected_commit}",
            }
        )
    if (
        expected_tag
        and pin.tag != expected_tag
        and not (
            pin.kind == "dependency"
            and pin.tag is None
            and expected_commit
            and pin.commit == expected_commit
        )
    ):
        findings.append(
            {
                "level": "error",
                "code": "pin-tag-mismatch",
                "message": f"pin records tag {pin.tag!r}, expected {expected_tag!r}",
            }
        )
    if expected_repository and pin.repository and pin.repository != expected_repository:
        findings.append(
            {
                "level": "error",
                "code": "pin-repository-mismatch",
                "message": (
                    f"pin names {pin.repository}, expected {expected_repository}; "
                    "a pin that names a fork tracks code this distribution does not publish"
                ),
            }
        )


def check_importer(
    repo_root: Path,
    *,
    expected_commit: Optional[str] = None,
    expected_tag: Optional[str] = None,
    expected_repository: Optional[str] = UPSTREAM_REPOSITORY,
    validate_specs: bool = True,
    typecheck_specs: bool = False,
    require_pin: bool = True,
    pin_path: Optional[Path] = None,
    pin_party: Optional[str] = None,
    require_pointer: bool = False,
    pointer_workflow: Optional[str] = None,
    pointer_job: Optional[str] = None,
) -> Dict[str, Any]:
    """Check one importer checkout and return a JSON-ready report.

    Findings carry ``level`` (``error`` fails the check, ``warning`` does not)
    and ``code`` so a caller can filter without parsing prose.

    Args:
        typecheck_specs: Also run ``GNNTypeChecker`` on every specification
            (needs ``validate_specs``). The compliance gate and the type
            checker accept different files, so a consumer that wants both
            verdicts asks for both; failures are ``spec-typecheck-failed``
            and the report gains ``specs.typecheck``.
        pin_path: Read this pin instead of discovering one. Needed where a
            repository keeps a differently named custody pin
            (``fep_formal``'s ``source-pin.json``) or where the conventional
            candidate list would pick a *different repository's* pin (the
            upstream GNN checkout pins its downstreams in
            ``.github/gnn-pair.json``).
        pin_party: Sub-record to read inside ``pin_path`` for a two-party pin.
        require_pointer: Also require ``.github/GNN.md`` to name the pin, the
            revision and the declared workflow and job.
    """
    repo_root = repo_root.resolve()
    findings: List[Dict[str, str]] = []
    report: Dict[str, Any] = {
        "repo": str(repo_root),
        "pin": None,
        "specs": {"count": 0, "files": [], "invalid": []},
        "findings": findings,
        "ok": False,
    }

    pin_file = find_pin(repo_root)
    if pin_path is not None:
        pin_file = pin_path if pin_path.is_absolute() else repo_root / pin_path
        if not pin_file.is_file():
            findings.append(
                {
                    "level": "error",
                    "code": "pin-missing",
                    "message": f"the declared pin {_relative(pin_file, repo_root)} is absent",
                }
            )
            pin_file = None
    pin: Optional[ImporterPin] = None
    dependency_pin: Optional[ImporterPin] = None
    dependency_failed = False
    dependency_file = repo_root / DEPENDENCY_PIN_PATH
    if pin_path is None and dependency_file.is_file():
        try:
            dependency_pin = read_dependency_pin(dependency_file)
        except PinError as exc:
            if pin_file is None:
                dependency_failed = True
                findings.append(
                    {"level": "error", "code": "pin-unreadable", "message": str(exc)}
                )
            else:
                findings.append(
                    {
                        "level": "warning",
                        "code": "pin-dependency-unreadable",
                        "message": str(exc),
                    }
                )
    if pin_file is None and dependency_pin is not None:
        pin = dependency_pin
        _record_pin(report, pin, repo_root)
        _check_pin_identity(
            pin, findings, expected_commit, expected_tag, expected_repository
        )
    elif pin_file is None:
        if pin_path is not None:
            pass  # the absent declared pin is already the finding
        elif dependency_failed:
            pass  # the unreadable dependency pin is already the finding
        elif require_pin:
            findings.append(
                {
                    "level": "error",
                    "code": "pin-missing",
                    "message": "no GNN pin file found (looked for "
                    + ", ".join(PIN_CANDIDATES)
                    + f", and a GNN git dependency in {DEPENDENCY_PIN_PATH})",
                }
            )
        else:
            findings.append(
                {
                    "level": "warning",
                    "code": "pin-missing",
                    "message": "no GNN pin file; the specification files are still validated",
                }
            )
    else:
        try:
            pin = read_pin(pin_file, party=pin_party)
        except PinError as exc:
            findings.append(
                {"level": "error", "code": "pin-unreadable", "message": str(exc)}
            )
        else:
            _record_pin(report, pin, repo_root)
            if dependency_pin is not None and dependency_pin.commit != pin.commit:
                findings.append(
                    {
                        "level": "error",
                        "code": "pin-conflict",
                        "message": (
                            f"{_relative(pin.path, repo_root)} records {pin.commit}, but "
                            f"{DEPENDENCY_PIN_PATH} depends on GNN at {dependency_pin.commit}"
                        ),
                    }
                )
            _check_pin_identity(
                pin, findings, expected_commit, expected_tag, expected_repository
            )

    try:
        specs = discover_specs(repo_root, pin)
    except (PinError, OSError) as exc:
        specs = []
        findings.append(
            {"level": "error", "code": "spec-path-unsafe", "message": str(exc)}
        )
    report["specs"]["count"] = len(specs)
    report["specs"]["files"] = [str(path.relative_to(repo_root)) for path in specs]
    for spec in specs:
        if not spec.is_file():
            findings.append(
                {
                    "level": "error",
                    "code": "spec-missing",
                    "message": f"{spec.relative_to(repo_root)} is declared by the pin but absent",
                }
            )
            continue
        if not validate_specs:
            continue
        try:
            _contained_spec(repo_root, spec.relative_to(repo_root).as_posix())
            errors = _validate_spec(spec)
        except (PinError, OSError) as exc:
            findings.append(
                {"level": "error", "code": "spec-path-unsafe", "message": str(exc)}
            )
            continue
        try:
            version = declared_spec_version(spec.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            version = None
        if version is not None and version not in SUPPORTED_SPEC_VERSIONS:
            findings.append(
                {
                    "level": "warning",
                    "code": "spec-version-unknown",
                    "message": (
                        f"{spec.relative_to(repo_root)}: GNNVersionAndFlags declares "
                        f"GNN v{version}; supported: "
                        + ", ".join(f"v{v}" for v in sorted(SUPPORTED_SPEC_VERSIONS))
                    ),
                }
            )
        if errors:
            report["specs"]["invalid"].append(
                {"file": str(spec.relative_to(repo_root)), "errors": errors}
            )
            findings.append(
                {
                    "level": "error",
                    "code": "spec-invalid",
                    "message": f"{spec.relative_to(repo_root)}: {errors[0]}",
                }
            )
        if typecheck_specs:
            typecheck = report["specs"].setdefault(
                "typecheck", {"checked": 0, "failed": []}
            )
            typecheck["checked"] += 1
            type_errors = _typecheck_spec(spec)
            if type_errors:
                typecheck["failed"].append(
                    {"file": str(spec.relative_to(repo_root)), "errors": type_errors}
                )
                findings.append(
                    {
                        "level": "error",
                        "code": "spec-typecheck-failed",
                        "message": f"{spec.relative_to(repo_root)}: {type_errors[0]}",
                    }
                )

    if pin is not None and not specs:
        findings.append(
            {
                "level": "warning",
                "code": "spec-absent",
                "message": "pin present but the repository carries no *.gnn.md specification",
            }
        )

    if require_pointer:
        if pin is None:
            findings.append(
                {
                    "level": "error",
                    "code": "pointer-unchecked",
                    "message": f"{POINTER_PATH} cannot be checked without a readable pin",
                }
            )
        else:
            pointer_findings = check_pointer(
                repo_root,
                pin,
                workflow=pointer_workflow,
                job=pointer_job,
            )
            findings.extend(pointer_findings)
            report["pointer"] = {
                "path": POINTER_PATH,
                "ok": not pointer_findings,
            }

    report["ok"] = not any(item["level"] == "error" for item in findings)
    return report


def _format_text(report: Dict[str, Any]) -> str:
    lines = [f"importer: {report['repo']}"]
    pin = report["pin"]
    if pin:
        party = f" [{pin['party']}]" if pin.get("party") else ""
        lines.append(
            f"  pin: {pin['path']}{party} -> {pin['tag'] or '(no tag)'} @ {pin['commit'][:10]}"
            f" (schema {pin['schema'] or 'unversioned'})"
        )
    else:
        lines.append("  pin: none")
    lines.append(f"  specs: {report['specs']['count']}")
    pointer = report.get("pointer")
    if pointer:
        lines.append(
            f"  pointer: {pointer['path']} -> {'ok' if pointer['ok'] else 'FAILED'}"
        )
    for item in report["findings"]:
        lines.append(f"  [{item['level']}] {item['code']}: {item['message']}")
    lines.append("  verdict: " + ("ok" if report["ok"] else "FAILED"))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m gnn.importers`` entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m gnn.importers",
        description="Check a downstream repository's GNN pin and specifications.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("check", help="check one importer checkout")
    check.add_argument("--repo", default=".", help="repository root to check")
    check.add_argument(
        "--expected-commit", default=None, help="upstream commit the pin must record"
    )
    check.add_argument(
        "--expected-tag", default=None, help="upstream tag the pin must record"
    )
    check.add_argument(
        "--expected-repository",
        default=UPSTREAM_REPOSITORY,
        help="repository the pin must name (empty string disables the check)",
    )
    check.add_argument(
        "--no-validate",
        action="store_true",
        help="read the pin and list specifications without parsing them",
    )
    check.add_argument(
        "--typecheck",
        action="store_true",
        help="also run GNN's type checker on each specification",
    )
    check.add_argument(
        "--allow-missing-pin",
        action="store_true",
        help="treat a missing pin as a warning instead of an error",
    )
    check.add_argument(
        "--pin",
        default=None,
        help="read this pin instead of discovering one (for a differently named custody pin)",
    )
    check.add_argument(
        "--pin-party",
        default=None,
        help="sub-record to read inside --pin for a two-party custody pin",
    )
    check.add_argument(
        "--require-pointer",
        action="store_true",
        help=f"also require {POINTER_PATH} to name the pin, revision, workflow and job",
    )
    check.add_argument(
        "--workflow",
        default=None,
        help="conformance workflow the pointer must name (with --require-pointer)",
    )
    check.add_argument(
        "--job",
        default=None,
        help="conformance job key the pointer must name (with --require-pointer)",
    )
    check.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = parser.parse_args(argv)

    report = check_importer(
        Path(args.repo),
        expected_commit=args.expected_commit,
        expected_tag=args.expected_tag,
        expected_repository=args.expected_repository or None,
        validate_specs=not args.no_validate,
        typecheck_specs=args.typecheck and not args.no_validate,
        require_pin=not args.allow_missing_pin,
        pin_path=Path(args.pin) if args.pin else None,
        pin_party=args.pin_party,
        require_pointer=args.require_pointer,
        pointer_workflow=args.workflow,
        pointer_job=args.job,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
