"""Lean verification runner: drives ``fep-formal bridge verify-document``.

Resolves the sibling ``fep_formal`` checkout (env ``FEP_FORMAL_ROOT`` overrides
the ``../fep_formal`` default; legacy root names remain supported), discovers emitted Lean/GNN documents under the
rendered target directory, and verifies each through the FEP_Formal bridge
``verify-document`` operation (bridge contract v0.7, Direction 2 S7:
well-formedness against the ``FEP.GnnDocument`` typed AST).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Optional, Union
from unicodedata import normalize

from gnn.execute.subprocess_envelope import (
    NEVER_STARTED,
    CancelToken,
    run_subprocess_envelope,
)

logger = logging.getLogger(__name__)

#: Canonical checkout override; FEP_LEAN_ROOT remains a deprecated alias.
FEP_FORMAL_ROOT_ENV: Final = "FEP_FORMAL_ROOT"
FEP_LEAN_ROOT_ENV: Final = "FEP_LEAN_ROOT"

#: Default ceiling for one verify-document invocation (Lean + Mathlib).
_VERIFY_TIMEOUT_SECONDS = 1800
_RECEIPT_SCHEMA_VERSION = 2
_MODEL_FAMILIES = frozenset(("finite", "continuous"))

#: Reviewed companion project identities: namespace, console script, entry point.
#: `fep-formal` is the canonical project; `fep_lean` is the released project name
#: of checkouts that predate the rename. Each identity binds its own namespace and
#: declared script, so an importable alias or a same-named directory cannot choose
#: the origin.
_FEP_CLI_CONTRACTS: Final = {
    "fep-formal": ("fep_formal", "fep-formal", "fep_formal.cli:main"),
    "fep_lean": ("fep_lean", "fep-lean", "fep_lean.cli:main"),
}


def resolve_fep_formal_root() -> Path | None:
    """Resolve the canonical checkout, retaining legacy environment/layout support.

    An explicit canonical override wins over the deprecated override, even
    when invalid. Without overrides, prefer the canonical sibling checkout.
    A candidate is admitted only when its declared project identity and console
    script select one physical CLI, so an importable alias cannot resolve it.
    """
    env = os.environ.get(FEP_FORMAL_ROOT_ENV)
    if env is None:
        env = os.environ.get(FEP_LEAN_ROOT_ENV)
    if env is not None and not env.strip():
        return None
    parent = Path(__file__).resolve().parents[4].parent
    candidates = (
        (Path(env),)
        if env is not None
        else (parent / "fep_formal", parent / "fep_lean")
    )
    for candidate in candidates:
        root = candidate.resolve()
        try:
            _fep_cli_contract(root)
        except FepRuntimeConfigurationError:
            continue
        return root
    return None


def resolve_fep_lean_root() -> Path | None:
    """Deprecated compatibility alias for :func:`resolve_fep_formal_root`."""
    return resolve_fep_formal_root()


def fep_bridge_executable(root: Path) -> str:
    """Select the console script declared by the checkout's project identity."""
    return _fep_cli_contract(root.resolve())[1]


class FepRuntimeConfigurationError(ValueError):
    """The companion's declared runtime cannot be safely selected."""


def _fep_cli_contract(root: Path) -> tuple[str, str]:
    """Select one physical CLI from the checkout's declared project metadata."""
    try:
        metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        project = metadata.get("project")
        if not isinstance(project, dict):
            raise FepRuntimeConfigurationError("Unsupported FEP project identity")
        name = project.get("name")
        contract = _FEP_CLI_CONTRACTS.get(name) if isinstance(name, str) else None
        if contract is None:
            raise FepRuntimeConfigurationError("Unsupported FEP project identity")
        namespace, script, target = contract
        scripts = project.get("scripts")
        if not isinstance(scripts, dict) or scripts.get(script) != target:
            raise FepRuntimeConfigurationError(
                "FEP CLI entry point differs from project identity"
            )
        cli = root / "src" / namespace / "cli.py"
        if not cli.is_file() or cli.resolve() != cli:
            raise FepRuntimeConfigurationError("FEP physical CLI source is unavailable")
    except (OSError, tomllib.TOMLDecodeError, UnicodeError):
        raise FepRuntimeConfigurationError(
            "FEP project metadata is missing or malformed"
        ) from None
    return namespace, script


@dataclass(frozen=True, slots=True)
class FepRuntimeInvocation:
    """Command and controlled child overrides; never contains caller secrets."""

    command: tuple[str, ...]
    environment: Mapping[str, str]


def fep_runtime_invocation(
    root: Path, arguments: Sequence[str]
) -> FepRuntimeInvocation:
    """Bind the exact companion uv pin, declared Python and installed environment."""
    root = root.resolve()
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        standalone = root / "uv.toml"
        uv_config = (
            tomllib.loads(standalone.read_text(encoding="utf-8"))
            if standalone.is_file()
            else None
        )
        python = (root / ".python-version").read_text(encoding="utf-8").strip()
    except (OSError, tomllib.TOMLDecodeError, UnicodeError):
        raise FepRuntimeConfigurationError(
            "FEP runtime metadata is missing or malformed"
        ) from None
    tool = project.get("tool", {})
    project_uv = tool.get("uv", {}) if isinstance(tool, dict) else None
    if not isinstance(project_uv, dict):
        raise FepRuntimeConfigurationError("FEP uv metadata must be a table")
    config = uv_config if uv_config is not None else project_uv
    pin = config.get("required-version")
    if (
        not isinstance(pin, str)
        or re.fullmatch(r"==[0-9]+\.[0-9]+\.[0-9]+", pin) is None
    ):
        raise FepRuntimeConfigurationError(
            "FEP requires an exact stable uv version pin"
        )
    if uv_config is not None and project_uv.get("required-version", pin) != pin:
        raise FepRuntimeConfigurationError("FEP uv metadata contains conflicting pins")
    if re.fullmatch(r"3\.[0-9]+(?:\.[0-9]+)?", python) is None:
        raise FepRuntimeConfigurationError("FEP requires one declared CPython version")
    environment = root / ".venv"
    try:
        venv_metadata = (environment / "pyvenv.cfg").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise FepRuntimeConfigurationError(
            "FEP project environment is not installed"
        ) from None
    installed_versions = re.findall(
        r"^(?:version_info|version)\s*=\s*(3\.[0-9]+(?:\.[0-9]+)?)\s*$",
        venv_metadata,
        re.MULTILINE,
    )
    if not installed_versions or any(
        version.split(".")[: len(python.split("."))] != python.split(".")
        for version in installed_versions
    ):
        raise FepRuntimeConfigurationError(
            "FEP installed environment does not match declared Python"
        )
    return FepRuntimeInvocation(
        command=(
            "uv",
            "tool",
            "run",
            "--from",
            f"uv{pin}",
            "uv",
            "run",
            "--project",
            str(root),
            "--frozen",
            "--no-sync",
            "--python",
            python,
            *arguments,
        ),
        environment=MappingProxyType(
            {
                "UV_PROJECT_ENVIRONMENT": str(environment),
                "VIRTUAL_ENV": str(environment),
                "UV_PYTHON": python,
                "UV_PYTHON_DOWNLOADS": "never",
            }
        ),
    )


def lean_toolchain_available() -> bool:
    """True when a FEP_Formal checkout is resolvable for verification."""
    return resolve_fep_formal_root() is not None


_CHECKOUT_HINT = "Pass gnn_root pointing to the GNN source checkout containing src/gnn"


def _gnn_checkout(selected: str | Path | None) -> Path | None:
    """Bind the two FEP import routes to a source tree without importing either."""
    try:
        if selected is None:
            module = Path(__file__).resolve()
            if module.parts[-5:] != ("src", "gnn", "execute", "lean", "lean_runner.py"):
                return None
            root = module.parents[4]
        elif isinstance(selected, (str, Path)) and str(selected).strip():
            root = Path(selected).resolve(strict=True)
        else:
            return None
        package = root / "src" / "gnn"
        for name in (
            "__init__.py",
            "extract/__init__.py",
            "extract/pomdp_extractor.py",
            "schema/__init__.py",
        ):
            file = package / name
            if not file.is_file() or not file.resolve().is_relative_to(package):
                return None
    except (OSError, RuntimeError, ValueError):
        return None
    return root


def verify_document(
    document: Union[str, Path],
    receipt: Union[str, Path] | None = None,
    *,
    model: str = "finite",
    fail_on_warnings: bool = True,
    gnn_root: Union[str, Path] | None = None,
    timeout: int = _VERIFY_TIMEOUT_SECONDS,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Verify one emitted document via ``fep-formal bridge verify-document``.

    Returns a record with ``success`` plus either the parsed receipt or an
    ``error`` message captured from the bridge CLI (fail-closed). A fired
    ``cancel_token`` cancels the dispatch cooperatively inside the
    subprocess envelope (pre-spawn or mid-flight).
    """
    root = resolve_fep_formal_root()
    if root is None:
        logger.info(
            "ℹ️ FEP_Formal not available - skipping Lean verification (set %s)",
            FEP_FORMAL_ROOT_ENV,
        )
        return {"success": False, "error": "FEP_Formal not available"}

    gnn_root_path = _gnn_checkout(gnn_root)
    if gnn_root_path is None:
        return {
            "success": False,
            "error": _CHECKOUT_HINT,
            "return_code": NEVER_STARTED,
            "returncode": NEVER_STARTED,
        }

    document_path = Path(document).resolve()
    logger.debug(
        "Lean verification uses %s GNN sources",
        "explicitly selected" if gnn_root is not None else "in-tree",
    )
    destination = Path(receipt).absolute() if receipt is not None else None
    try:
        if destination is not None:
            if destination.resolve() == document_path or (
                destination.exists() and destination.samefile(document_path)
            ):
                raise ValueError("Lean receipt must not alias the input document")
            _check_receipt_destination(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix=".gnn-lean-verify-",
            dir=destination.parent if destination is not None else None,
        ) as directory:
            staged = Path(directory) / "receipt.json"
            record = _verify_document_impl(
                document_path,
                gnn_root_path,
                staged,
                model,
                fail_on_warnings,
                timeout,
                cancel_token=cancel_token,
            )
            if record["success"] and destination is not None:
                # The bridge protects its staging path. Check the publish path
                # separately so a receipt can only replace another receipt.
                try:
                    _check_receipt_destination(destination)
                    staged.replace(destination)
                except (OSError, ValueError) as error:
                    record.pop("receipt")
                    _receipt_failure(record, str(error))
            return record
    except (OSError, ValueError) as error:
        return {
            "success": False,
            "document": str(document_path),
            "error": str(error),
            "return_code": NEVER_STARTED,
            "returncode": NEVER_STARTED,
        }


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON member")
        obj[key] = value
    return obj


def _invalid_json_constant(_value: str) -> None:
    raise ValueError("invalid JSON constant")


def _read_receipt(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or non-regular bridge receipt")
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_invalid_json_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("unparseable bridge receipt JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("bridge receipt must be a JSON object")
    version = payload.get("schema_version")
    if type(version) is not int or version != _RECEIPT_SCHEMA_VERSION:
        raise ValueError("unsupported bridge receipt schema")
    digest = payload.get("document")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("invalid bridge receipt document SHA-256")
    if any(
        payload.get(key) not in ("finite", "continuous")
        for key in ("model_family", "extracted_family")
    ):
        raise ValueError("invalid bridge receipt model family")
    if payload.get("status") not in ("ok", "failed", "skipped"):
        raise ValueError("invalid bridge receipt status")
    toolchain = payload.get("toolchain")
    warnings = payload.get("warnings")
    if not isinstance(toolchain, dict) or not isinstance(toolchain.get("lean"), str):
        raise ValueError("invalid bridge receipt toolchain")
    if not isinstance(warnings, list) or any(
        not isinstance(item, str) for item in warnings
    ):
        raise ValueError("invalid bridge receipt warnings")
    return payload


def _check_receipt_destination(path: Path) -> None:
    if path.is_symlink():
        raise ValueError("refusing to replace a Lean receipt symlink")
    if path.exists():
        _read_receipt(path)


def _document_sha256(path: Path) -> str:
    with path.open("rb") as document:
        return file_digest(document, "sha256").hexdigest()


def _receipt_failure(record: dict[str, Any], message: str) -> None:
    record.update(success=False, error=message, receipt_error=message)


def _verify_document_impl(
    document_path: Path,
    gnn_root_path: Path,
    receipt_path: Path,
    model: str,
    fail_on_warnings: bool,
    timeout: int,
    cancel_token: CancelToken | None,
) -> dict[str, Any]:
    if model not in _MODEL_FAMILIES:
        raise ValueError("unknown Lean model family")
    root = Path(_lean_cwd(gnn_root_path))
    arguments = [
        fep_bridge_executable(root),
        "bridge",
        "verify-document",
        "--gnn-root",
        str(gnn_root_path),
        "--document",
        str(document_path),
        "--model",
        model,
        "--receipt",
        str(receipt_path),
    ]
    if fail_on_warnings:
        arguments.append("--fail-on-warnings")
    try:
        invocation = fep_runtime_invocation(root, arguments)
    except FepRuntimeConfigurationError as error:
        return {
            "success": False,
            "document": str(document_path),
            "error": str(error),
            "error_type": type(error).__name__,
            "return_code": NEVER_STARTED,
            "returncode": NEVER_STARTED,
        }
    document_sha256 = _document_sha256(document_path)
    command = list(invocation.command)

    record: dict[str, Any] = {
        "success": False,
        "document": str(document_path),
        "command": command,
    }
    envelope = run_subprocess_envelope(
        command,
        timeout=timeout,
        cwd=str(root),
        env=dict(invocation.environment),
        cancel_token=cancel_token,
    )
    # Canonical ``return_code`` key (MAJ-10); ``returncode`` kept for
    # existing consumers of the lean record.
    record["return_code"] = envelope["return_code"]
    record["returncode"] = envelope["return_code"]
    if envelope.get("cancelled"):
        # Cooperative cancel (pre-spawn or mid-flight): surface it so
        # callers can distinguish cancellation from a bridge failure.
        record["cancelled"] = True
        record["error_type"] = envelope.get("error_type", "Cancelled")
        record["error"] = envelope.get("error") or "verify-document cancelled"
        return record
    if envelope["success"] and envelope["return_code"] == 0:
        try:
            payload = _read_receipt(receipt_path)
            if (
                payload["document"] != document_sha256
                or _document_sha256(document_path) != document_sha256
            ):
                raise ValueError(
                    "bridge receipt does not match the current document bytes"
                )
            if payload["model_family"] != model or payload["extracted_family"] != model:
                raise ValueError(
                    "bridge receipt model family differs from the requested family"
                )
            if payload["status"] != "ok":
                raise ValueError("bridge receipt did not report status ok")
            if fail_on_warnings and payload["warnings"]:
                raise ValueError("bridge receipt reported warnings")
        except (OSError, ValueError) as error:
            _receipt_failure(record, str(error))
        else:
            record.update(success=True, receipt=payload)
        return record

    if envelope["return_code"] == NEVER_STARTED:
        # Timeout or invocation failure (OSError) — fail closed with the cause.
        record["error"] = (
            f"verify-document invocation failed: {envelope.get('error', '')}"
        )
        return record

    record["error"] = (
        envelope["stderr"] or envelope["stdout"] or "verify-document failed"
    ).strip()[-2000:]
    return record


def _lean_cwd(gnn_root_path: Path) -> str:
    """Resolve the FEP_Formal cwd for the subprocess envelope."""
    root = resolve_fep_formal_root()
    return str(root) if root is not None else str(gnn_root_path.parent)


def run_lean_scripts(
    rendered_simulators_dir: Union[str, Path],
    execution_output_dir: Union[str, Path] | None = None,
    recursive_search: bool = True,
    verbose: bool = False,
    timeout: Optional[int] = None,
    *,
    gnn_root: Union[str, Path] | None = None,
    cancel_token: CancelToken | None = None,
) -> bool:
    """Verify every emitted Lean/GNN document under the target directory.

    Mirrors the per-framework runner contract: returns ``True`` when every
    discovered document verifies (or when there is nothing to verify),
    ``False`` when the FEP_Formal checkout is unavailable or any document
    fails. Per-document receipts are written under ``execution_output_dir``.
    When ``timeout`` is given it overrides the per-document ceiling;
    ``None`` keeps ``verify_document``'s default. ``cancel_token`` threads
    into every per-document call; the envelope owns the cooperative checks
    (pre-spawn and mid-flight). Pass ``gnn_root`` from an installed distribution
    to select a trusted source checkout for bridge imports.
    """
    if resolve_fep_formal_root() is None:
        logger.info(
            "ℹ️ FEP_Formal not available - skipping Lean verification (set %s)",
            FEP_FORMAL_ROOT_ENV,
        )
        return False

    if gnn_root is not None:
        gnn_root = _gnn_checkout(gnn_root)
        if gnn_root is None:
            logger.error(_CHECKOUT_HINT)
            return False

    target = Path(rendered_simulators_dir)
    glob = target.rglob if recursive_search else target.glob
    documents = sorted(set(glob("*.lean")))
    documents += sorted(path for path in glob("*.md") if _is_gnn_document(path))

    output_dir = Path(execution_output_dir) if execution_output_dir else target / "lean"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not documents:
        logger.info("ℹ️ No Lean/GNN documents found to verify")
        return True

    stem_keys = [normalize("NFC", path.stem).casefold() for path in documents]
    stem_counts = Counter(stem_keys)
    collision_dir = output_dir / "by-path"
    if any(count > 1 for count in stem_counts.values()) and collision_dir.is_symlink():
        logger.error("Refusing linked Lean receipt directory: %s", collision_dir)
        return False
    all_ok = True
    for document, stem_key in zip(documents, stem_keys, strict=True):
        if stem_counts[stem_key] == 1:
            receipt_path = output_dir / f"{document.stem}-receipt.json"
        else:
            relative = document.relative_to(target).as_posix()
            path_digest = sha256(os.fsencode(relative)).hexdigest()
            receipt_path = collision_dir / f"{path_digest}-receipt.json"
        if timeout is not None:
            record = verify_document(
                document,
                receipt_path,
                gnn_root=gnn_root,
                timeout=timeout,
                cancel_token=cancel_token,
            )
        else:
            record = verify_document(
                document, receipt_path, gnn_root=gnn_root, cancel_token=cancel_token
            )
        ok = bool(record.get("success"))
        all_ok = all_ok and ok
        status_icon = "✅" if ok else "❌"
        message = record.get("error", "well-formed")
        if ok or verbose:
            logger.info(f"{status_icon} Lean verification {document.name}: {message}")
        else:
            logger.warning(
                f"{status_icon} Lean verification {document.name}: {message}"
            )
    return all_ok


def _is_gnn_document(path: Path) -> bool:
    """A GNN ``.md`` document carries the required ``GNNSection`` header."""
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        return False
    return "## GNNSection" in head
