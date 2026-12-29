"""Matrix values kept in ``.npy`` files beside a GNN specification.

``InitialParameterization`` text is bounded (``MATRIX_MAX_LEN``), which stops a
dense ``B[N,N,N]`` near N=100. A larger value can live in a NumPy file::

    B=@file("tables/B.npy", sha256="<64 hex digits>")

The rules keep a specification self-contained and reproducible:

- the path is relative, uses ``/`` and stays inside the specification's folder
  (symbolic links are resolved before the check);
- the SHA-256 is required, and is checked against the same bytes that are read;
- only plain ``.npy`` arrays load: ``allow_pickle`` is always off, entries must
  be finite real numbers, and at most :data:`MATRIX_FILE_MAX_ELEMENTS` of them.

Readers compare the array with the variable's ``StateSpaceBlock`` declaration
through ``gnn.schemas.matrix_literal``, the same rule as a written literal.

Renderers use :func:`externalise_large_arrays` for the reverse trip: a value too
large to embed as source text is written beside the generated script.

This leaf imports only the standard library; NumPy is imported inside the
functions that need it, so ``gnn.extract`` stays light at import time.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "EMBED_MAX_ELEMENTS",
    "MATRIX_FILE_KEY",
    "MATRIX_FILE_MAX_ELEMENTS",
    "MatrixFileError",
    "MatrixFileReference",
    "externalise_large_arrays",
    "find_matrix_files",
    "load_matrix_file",
    "parse_matrix_file_reference",
    "read_matrix_file_bytes",
    "restore_external_arrays",
    "write_matrix_file",
]

#: Largest array one file may hold: a dense 256 x 256 x 256 tensor. Extraction
#: and canonicalisation hold values as nested lists (about 32 bytes an entry,
#: several copies), so memory, not the file format, sets this bound.
MATRIX_FILE_MAX_ELEMENTS = 256**3

#: Largest array a renderer writes as source text: a dense 64 x 64 x 64 tensor.
EMBED_MAX_ELEMENTS = 64**3

#: Marks an externalised array inside a rendered specification.
MATRIX_FILE_KEY = "$gnn_matrix_file"

#: Header allowance on top of the array data (``.npy`` headers are far smaller).
_HEADER_ALLOWANCE = 64 * 1024

_REFERENCE = re.compile(
    r'^@file\(\s*"(?P<path>[^"\r\n]+)"\s*,\s*sha256\s*=\s*"(?P<sha256>[0-9a-fA-F]{64})"\s*\)'
    r"\s*(?:#.*)?$"
)


class MatrixFileError(ValueError):
    """A matrix file reference is malformed or its file cannot be accepted."""


@dataclass(frozen=True)
class MatrixFileReference:
    """A relative ``.npy`` path and the SHA-256 its contents must have."""

    path: str
    sha256: str


def parse_matrix_file_reference(text: str) -> MatrixFileReference | None:
    """Read ``@file("name.npy", sha256="...")``.

    Returns ``None`` when ``text`` is not a file reference at all. Text that
    starts like one but is malformed raises, so a typing slip is never kept as
    an ordinary string value.
    """
    value = text.strip()
    if not value.startswith("@file"):
        return None
    match = _REFERENCE.match(value)
    if match is None:
        raise MatrixFileError(
            'expected @file("relative/name.npy", sha256="<64 hex digits>")'
        )
    path = match.group("path")
    parts = PurePosixPath(path).parts
    if (
        "\\" in path
        or ":" in path
        or PurePosixPath(path).is_absolute()
        or ".." in parts
        or not path.endswith(".npy")
    ):
        raise MatrixFileError(
            f"matrix file {path!r} must be a relative .npy path inside the "
            "specification's folder"
        )
    return MatrixFileReference(path=path, sha256=match.group("sha256").lower())


def find_matrix_files(content: str, root: Path) -> dict[str, Path]:
    """Map each table a specification names to its existing file under ``root``.

    For staging a specification elsewhere with its tables. References that are
    malformed, missing or outside the folder are left out here; reading the
    specification reports them.
    """
    base = Path(root).resolve()
    found: dict[str, Path] = {}
    for line in content.splitlines():
        _, separator, value = line.partition("=")
        if not separator or line.lstrip().startswith("#"):
            continue
        try:
            reference = parse_matrix_file_reference(value)
        except MatrixFileError:
            continue
        if reference is None:
            continue
        target = (base / reference.path).resolve()
        if target.is_relative_to(base) and target.is_file():
            found[PurePosixPath(reference.path).as_posix()] = target
    return found


def read_matrix_file_bytes(reference: MatrixFileReference, root: Path | None) -> bytes:
    """Read the bounded, hash-checked bytes used by both staging and loading."""
    if root is None:
        raise MatrixFileError(
            f"matrix file {reference.path!r} needs the specification's folder; "
            "extract from the file rather than from its text"
        )
    base = Path(root).resolve()
    target = (base / reference.path).resolve()
    if not target.is_relative_to(base):
        raise MatrixFileError(
            f"matrix file {reference.path!r} leaves the specification's folder"
        )
    if not target.is_file():
        raise MatrixFileError(f"matrix file {reference.path!r} was not found")
    byte_limit = MATRIX_FILE_MAX_ELEMENTS * 8 + _HEADER_ALLOWANCE
    with target.open("rb") as handle:
        data = handle.read(byte_limit + 1)
    if len(data) > byte_limit:
        raise MatrixFileError(
            f"matrix file {reference.path!r} exceeds {byte_limit} bytes"
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != reference.sha256:
        raise MatrixFileError(
            f"matrix file {reference.path!r} has SHA-256 {digest}, "
            f"not the declared {reference.sha256}"
        )
    return data


def load_matrix_file(reference: MatrixFileReference, root: Path | None) -> np.ndarray:
    """Return the referenced array after every check in the module docstring."""
    import numpy as np

    data = read_matrix_file_bytes(reference, root)
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        raise MatrixFileError(
            f"matrix file {reference.path!r} is not a plain .npy array: {exc}"
        ) from exc
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise MatrixFileError(
            f"matrix file {reference.path!r} must hold real numbers in one array"
        )
    if array.size > MATRIX_FILE_MAX_ELEMENTS:
        raise MatrixFileError(
            f"matrix file {reference.path!r} holds {array.size} entries; "
            f"the limit is {MATRIX_FILE_MAX_ELEMENTS}"
        )
    if array.ndim == 0 or array.size == 0:
        raise MatrixFileError(f"matrix file {reference.path!r} holds no matrix")
    if not np.isfinite(array).all():
        raise MatrixFileError(
            f"matrix file {reference.path!r} holds a non-finite entry"
        )
    return array


def write_matrix_file(array: Any, path: Path) -> str:
    """Write ``array`` as a plain ``.npy`` file and return its SHA-256."""
    import numpy as np

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _element_count(value: Any) -> int:
    """Count entries of an array or rectangular nested list by its first items."""
    size = getattr(value, "size", None)
    if isinstance(size, int):
        return size
    count = 1
    while isinstance(value, (list, tuple)):
        if not value:
            return 0
        count *= len(value)
        value = value[0]
    return count if isinstance(value, (int, float)) else 0


def externalise_large_arrays(
    value: Any, script_path: Path, _seen: dict[str, dict[str, str]] | None = None
) -> Any:
    """Replace arrays above :data:`EMBED_MAX_ELEMENTS` with file markers.

    Each distinct array is written once beside ``script_path``, named after the
    script and the start of its content hash. Smaller values are returned
    unchanged, so ordinary models keep their self-contained scripts.
    """
    seen = {} if _seen is None else _seen
    if isinstance(value, dict):
        return {
            key: externalise_large_arrays(item, script_path, seen)
            for key, item in value.items()
        }
    if _element_count(value) > EMBED_MAX_ELEMENTS:
        import numpy as np

        array = np.asarray(value, dtype=np.float64)
        key = f"{array.shape}:{hashlib.sha256(array.tobytes()).hexdigest()}"
        if key not in seen:
            name = f"{script_path.stem}.{key.rsplit(':', 1)[1][:12]}.npy"
            digest = write_matrix_file(array, script_path.with_name(name))
            seen[key] = {MATRIX_FILE_KEY: name, "sha256": digest}
        return dict(seen[key])
    if isinstance(value, (list, tuple)) and any(
        isinstance(item, (dict, list, tuple)) for item in value
    ):
        return [externalise_large_arrays(item, script_path, seen) for item in value]
    return value


def restore_external_arrays(
    value: Any, root: Path, _seen: dict[str, Any] | None = None
) -> Any:
    """Load every marker left by :func:`externalise_large_arrays` as nested lists."""
    seen = {} if _seen is None else _seen
    if isinstance(value, dict):
        if set(value) == {MATRIX_FILE_KEY, "sha256"}:
            name = value[MATRIX_FILE_KEY]
            if name not in seen:
                seen[name] = load_matrix_file(
                    MatrixFileReference(name, value["sha256"]), root
                ).tolist()
            return seen[name]
        return {
            key: restore_external_arrays(item, root, seen)
            for key, item in value.items()
        }
    if isinstance(value, list) and any(isinstance(item, dict) for item in value):
        return [restore_external_arrays(item, root, seen) for item in value]
    return value
