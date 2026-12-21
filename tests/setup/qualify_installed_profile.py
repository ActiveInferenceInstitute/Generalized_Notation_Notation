"""Standalone wheel witnesses; run with python -I outside the checkout."""

import argparse
import hashlib
import importlib
import json
import os
import pathlib
import platform
import subprocess
import sys
from collections.abc import Iterable
from importlib import metadata


def check_requirements(
    distributions: Iterable[metadata.Distribution], extras: tuple[str, ...] = ()
) -> tuple[int, int]:
    """Check every Python bound and GNN's active direct requirements."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name

    python = platform.python_version()
    installed = {}
    problems = []
    bounds = 0
    for dist in distributions:
        record = dist.metadata
        name = canonicalize_name(record["Name"])
        if name in installed:
            raise RuntimeError(f"duplicate installed distribution {name}")
        installed[name] = dist
        requires = record.get("Requires-Python")
        if requires:
            bounds += 1
            if not SpecifierSet(requires).contains(python, prereleases=True):
                problems.append(f"{name}=={dist.version} requires Python {requires}")

    project = installed.get("generalized-notation-notation")
    if project is None:
        raise RuntimeError("missing installed GNN distribution")
    available = set(project.metadata.get_all("Provides-Extra", []))
    for extra in extras:
        if extra not in available:
            raise RuntimeError(f"unknown GNN extra {extra!r}")
    direct = 0
    for req in map(Requirement, project.requires or ()):
        if req.marker and not any(
            req.marker.evaluate({"extra": extra}) for extra in ("", *extras)
        ):
            continue
        direct += 1
        found = installed.get(canonicalize_name(req.name))
        if found is None:
            problems.append(f"missing {req}")
        elif not req.specifier.contains(found.version, prereleases=True):
            problems.append(f"{req.name}=={found.version} does not satisfy {req}")
    if problems:
        raise RuntimeError(
            f"Python {python} installed requirements failed\n"
            + "\n".join(sorted(problems))
        )
    return bounds, direct


def check_storage(root: pathlib.Path, *, write: bool) -> None:
    """Write fresh chunked arrays or reopen them with another installed profile."""
    import h5py
    import ml_dtypes
    import numpy as np
    import tensorstore as ts

    if write:
        root.mkdir()
    elif not root.is_dir():
        raise FileNotFoundError(root)
    context = ts.Context(
        {"file_io_concurrency": {"limit": 1}, "data_copy_concurrency": {"limit": 1}}
    )
    result = {
        "python": platform.python_version(),
        "tensorstore": metadata.version("tensorstore"),
        "h5py": h5py.__version__,
        "hdf5": h5py.version.hdf5_version,
        "mode": "write" if write else "read",
    }
    for name, dtype, encoding in (
        ("float32", np.float32, "<f4"),
        ("bfloat16", ml_dtypes.bfloat16, "bfloat16"),
    ):
        spec = {
            "driver": "zarr",
            "kvstore": {"driver": "file", "path": (root / name).as_posix() + "/"},
        }
        original = (np.arange(63).reshape(7, 9) / 8 - 3).astype(dtype)
        patch = (np.arange(24).reshape(4, 6) / 16 + 10).astype(dtype)
        expected = original.copy()
        expected[1:5, 2:8] = patch
        if write:
            layout = {
                "shape": [7, 9],
                "chunks": [3, 4],
                "dtype": encoding,
                "compressor": None,
            }
            store = ts.open(
                {**spec, "metadata": layout}, create=True, context=context
            ).result()
            store.write(original).result()
            store[1:5, 2:8].write(patch).result()
        reader = ts.open(spec, open=True, read=True, context=context).result()
        actual = reader.read().result()
        np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(
            reader[1:6, 3:9].read().result(), expected[1:6, 3:9], strict=True
        )
        if name == "float32":
            path = root / "data.h5"
            if write:
                with h5py.File(path, "x") as target:
                    target.create_dataset("reading", data=expected, compression="gzip")
            with h5py.File(path, "r") as source:
                reading = source["reading"]
                assert reading.compression == "gzip"
                np.testing.assert_array_equal(reading[:], expected, strict=True)
                np.testing.assert_array_equal(
                    reading[1:6, 3:9], expected[1:6, 3:9], strict=True
                )
        result[name] = hashlib.sha256(actual.tobytes()).hexdigest()
    print(json.dumps(result, sort_keys=True))


def qualify(profile: str, extras: tuple[str, ...] = ()) -> None:
    """Check the graph first, then the profile's public interfaces."""
    if not sys.flags.isolated or sys.flags.optimize:
        raise RuntimeError("Run with python -I and assertions enabled")
    if profile in {"api", "lsp"}:
        extras = (profile,)
    bounds, direct = check_requirements(metadata.distributions(), extras)
    print(
        f"Python {platform.python_version()} satisfies {bounds} Python bounds and {direct} active GNN requirements"
    )
    import gnn
    import gnn.importers
    import gnn.parsers
    import gnn.types
    import gnn.validation.semantic_witness

    assert (
        pathlib.Path(gnn.__file__)
        .resolve()
        .is_relative_to(pathlib.Path(sys.prefix).resolve())
    )
    if profile == "metadata":
        return
    if profile == "base":
        for module in ("app", "auth", "parity", "rate_limit", "responses"):
            try:
                importlib.import_module(f"gnn.api.{module}")
            except ImportError as exc:
                assert "generalized-notation-notation[api]" in str(exc), str(exc)
            else:
                raise AssertionError(f"base unexpectedly loaded api.{module}")
    if profile == "api":
        from fastapi.testclient import TestClient

        from gnn.api.app import create_app as create_run_app
        from gnn.api.server import create_app as create_job_app

        os.environ["GNN_API_ROOT"] = str(pathlib.Path.cwd().resolve())
        os.environ["GNN_RATE_LIMIT"] = "0"
        parity = {
            "/api/v1/validate",
            "/api/v1/parse",
            "/api/v1/extract",
            "/api/v1/render",
            "/api/v1/graph",
            "/api/v1/templates",
            "/api/v1/models",
            "/api/v1/preflight",
            "/api/v1/report",
            "/api/v1/reproduce",
            "/api/v1/pull",
        }
        for factory in (create_run_app, create_job_app):
            app = factory()
            paths = {route.path for route in app.routes}
            assert parity <= paths
            with TestClient(app) as client:
                response = client.get("/api/v1/health")
                assert response.status_code == 200, response.text
                response = client.get("/api/v1/templates")
                assert response.status_code == 200, response.text
                assert response.json()["status"] == "success"
                response = client.post(
                    "/api/v1/parse", json={"file_path": "missing.gnn.md"}
                )
                assert response.status_code == 404, response.text
                assert response.json()["status"] == "error"
            print(json.dumps(sorted(paths)))
    elif profile == "lsp":
        from gnn.lsp import PYGLS_AVAILABLE

        assert PYGLS_AVAILABLE
        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"processId": None, "rootUri": None, "capabilities": {}},
            },
            {"jsonrpc": "2.0", "method": "initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "shutdown"},
            {"jsonrpc": "2.0", "method": "exit"},
        ]
        wire = b""
        for request in requests:
            body = json.dumps(request).encode()
            wire += f"Content-Length: {len(body)}\r\n\r\n".encode() + body
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "from gnn.lsp import start_server; start_server()",
            ],
            input=wire,
            capture_output=True,
            timeout=30,
            check=True,
        )
        responses = {}
        remaining = child.stdout
        while remaining:
            header, separator, body = remaining.partition(b"\r\n\r\n")
            assert separator
            headers = dict(line.split(b":", 1) for line in header.split(b"\r\n"))
            length = int(
                next(
                    value
                    for key, value in headers.items()
                    if key.lower() == b"content-length"
                )
            )
            response = json.loads(body[:length])
            if "id" in response:
                responses[response["id"]] = response
            remaining = body[length:]
        assert "capabilities" in responses[1]["result"]
        assert responses[2] == {"jsonrpc": "2.0", "id": 2, "result": None}
        print(json.dumps(responses))
    print(f"{profile}: installed public imports passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["base", "api", "lsp", "metadata"])
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Check a GNN extra with the metadata profile. Repeat for combined installs.",
    )
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument(
        "--write-storage",
        type=pathlib.Path,
        help="Create a fresh Zarr and HDF5 fixture directory",
    )
    storage.add_argument(
        "--read-storage",
        type=pathlib.Path,
        help="Reopen fixtures without writing to them",
    )
    args = parser.parse_args()
    if args.extra and args.profile != "metadata":
        parser.error("--extra requires the metadata profile")
    qualify(args.profile, tuple(args.extra))
    folder = args.write_storage or args.read_storage
    if folder is not None:
        check_storage(folder.resolve(), write=args.write_storage is not None)
