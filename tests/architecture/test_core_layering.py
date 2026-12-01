"""Core-layer ratchet: the reader core never imports a runtime package.

GNN's top-level packages formed one strongly connected import component of
nineteen packages, held together by ``gnn.utils`` (the hub every package
imports) reaching back up into ``gnn.pipeline``, ``gnn.execute`` and
``gnn.processing``, by the type checker reaching into the pipeline for model
discovery and by the schema validator reaching into ``gnn.testing``. Phase 1
of splitting GNN into a family of packages decycles that core. These
contracts keep it decycled:

* **Static edges.** No module of a core package (:data:`CORE_PACKAGES`)
  imports a non-core ``gnn`` package, at module scope, in a function, under
  ``TYPE_CHECKING`` or through a literal ``importlib`` call, except the
  upward alias modules in :data:`UPWARD_ALIASES`.
* **Aliases stay aliases.** Each allowlisted module only re-exports the same
  objects from its new home; it holds no logic and the list may only shrink.
* **Lazy surfaces.** In a fresh interpreter, importing every core module and
  resolving every lazily exported name (PEP 562 maps included) loads no
  runtime package, apart from the names that resolve through an alias.
* **Cycles only shrink.** The strongly connected components of the top-level
  package graph (alias edges excluded) are frozen in :data:`KNOWN_SCCS`, and
  no component mixes core and runtime packages.
"""

from __future__ import annotations

import ast
import functools
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from tests.architecture.core_layers import CORE_PACKAGES, UPWARD_ALIASES
from tests.architecture.test_dependency_direction import (
    GNN_ROOT,
    REPO_ROOT,
    SRC_ROOT,
    iter_import_edges,
)

pytestmark = pytest.mark.fast

#: Names a core package exports lazily through an alias module. Resolving one
#: loads ``gnn.pipeline``; every other lazily exported core name must not.
#: May only shrink, together with :data:`UPWARD_ALIASES`.
ALIAS_EXPORTS: dict[str, frozenset[str]] = {
    "gnn.utils": frozenset(
        {
            "create_standardized_pipeline_script",
            "validate_pipeline_step_sequence",
            "validate_step_prerequisites",
        }
    ),
    "gnn.utils.pipeline_orchestration": frozenset(
        {
            "PIPELINE_SCRIPT_STEPS",
            "PIPELINE_STEP_DEPENDENCIES",
            "PIPELINE_STEP_SCRIPTS",
            "UTILS_AVAILABLE",
            "check_pipeline_readiness",
            "create_standardized_pipeline_script",
            "dependency_scripts_for_script",
            "dependency_steps_for_step",
            "normalize_script_name",
            "resolve_step_dependencies",
            "step_number_for_script",
            "validate_pipeline_step_sequence",
            "validate_step_outputs",
            "validate_step_prerequisites",
        }
    ),
}

#: Strongly connected components of the top-level package graph with the
#: alias edges excluded, as measured after the phase-1 decycle. The set may
#: only shrink: cut a cycle, then update the row.
KNOWN_SCCS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset(
            {
                "analysis",
                "execute",
                "main",
                "pipeline",
                "processing",
                "render",
                "report",
                "visualization",
            }
        ),
        frozenset({"parsers", "schema_validator", "types"}),
    }
)


def _group(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != "gnn" or len(parts) < 2:
        return None
    return parts[1]


def _existing_groups() -> set[str]:
    groups = set()
    for child in GNN_ROOT.iterdir():
        if child.is_dir() and (child / "__init__.py").is_file():
            groups.add(child.name)
        elif child.suffix == ".py" and child.name != "__init__.py":
            groups.add(child.stem)
    return groups


def _core_module_paths() -> list[Path]:
    paths: list[Path] = []
    for group in sorted(CORE_PACKAGES):
        package = GNN_ROOT / group
        paths.extend(
            sorted(package.rglob("*.py"))
            if package.is_dir()
            else [package.with_suffix(".py")]
        )
    return paths


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


@functools.cache
def _all_edges() -> list[tuple[str, str, str]]:
    """``(source module, target module, location)`` for every gnn edge."""
    return [
        (edge.source, edge.target, f"{edge.path.relative_to(REPO_ROOT)}:{edge.line}")
        for edge in iter_import_edges(GNN_ROOT)
    ]


# ── Static edges ─────────────────────────────────────────────────────────────


def test_core_package_list_names_real_packages() -> None:
    assert CORE_PACKAGES <= _existing_groups()


def test_core_packages_import_only_core_packages() -> None:
    """No core module imports a runtime package, in any scope."""
    groups = _existing_groups()
    violations = sorted(
        f"{location}: {source} -> {target}"
        for source, target, location in _all_edges()
        if _group(source) in CORE_PACKAGES
        and source not in UPWARD_ALIASES
        and (target_group := _group(target)) in groups
        and target_group not in CORE_PACKAGES
    )
    assert violations == []


def test_upward_aliases_are_pure_reexports_of_their_new_home() -> None:
    """An alias imports only its new home, re-exports and defines nothing."""
    import importlib

    for alias, home in UPWARD_ALIASES.items():
        path = SRC_ROOT.joinpath(*alias.split(".")).with_suffix(".py")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for index, node in enumerate(tree.body):
            if index == 0 and isinstance(node, ast.Expr):
                continue  # docstring
            if isinstance(node, ast.ImportFrom) and node.module == home:
                continue
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "__all__"
            ):
                continue
            pytest.fail(f"{path}:{node.lineno} is not a pure re-export of {home}")
        alias_module = importlib.import_module(alias)
        home_module = importlib.import_module(home)
        assert alias_module.__all__, alias
        for name in alias_module.__all__:
            assert getattr(alias_module, name) is getattr(home_module, name), name


def test_upward_alias_rows_are_live() -> None:
    """Delete an alias row once nothing needs the old path."""
    edges = {(source, target) for source, target, _ in _all_edges()}
    for alias, home in UPWARD_ALIASES.items():
        assert (alias, home) in edges, f"stale alias row: {alias}"


def test_alias_exports_resolve_to_the_new_homes() -> None:
    import importlib

    for package, names in ALIAS_EXPORTS.items():
        module = importlib.import_module(package)
        for name in names:
            owners = [
                importlib.import_module(home)
                for home in UPWARD_ALIASES.values()
                if hasattr(importlib.import_module(home), name)
            ]
            assert owners, f"{package}.{name} has no new home"
            assert any(getattr(module, name) is getattr(o, name) for o in owners)


# ── Lazy surfaces, in a fresh interpreter ────────────────────────────────────

_PROBE = """
import importlib, json, sys
modules, lazy, skip, core = (json.loads(arg) for arg in sys.argv[1:5])
for name in modules:
    importlib.import_module(name)
for package in lazy:
    module = sys.modules[package]
    for name in getattr(module, "__all__", ()):
        if name not in skip.get(package, ()):
            getattr(module, name)
loaded = sorted(
    name for name in sys.modules
    if name.startswith("gnn.") and name.split(".")[1] not in core
)
print(json.dumps(loaded))
"""


def test_importing_the_core_and_its_lazy_exports_loads_no_runtime() -> None:
    """Eager and lazy (PEP 562) core imports stay inside the core."""
    modules = [
        _module_name(path)
        for path in _core_module_paths()
        if path.stem != "__main__" and _module_name(path) not in UPWARD_ALIASES
    ]
    lazy = []
    for path in _core_module_paths():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if any(
            isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
            for node in tree.body
        ):
            lazy.append(_module_name(path))
    assert "gnn.utils" in lazy and "gnn.utils.pipeline_orchestration" in lazy
    skip = {package: sorted(names) for package, names in ALIAS_EXPORTS.items()}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            json.dumps(modules),
            json.dumps(lazy),
            json.dumps(skip),
            json.dumps(sorted(CORE_PACKAGES)),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


# ── Cycles only shrink ───────────────────────────────────────────────────────


def package_graph() -> dict[str, set[str]]:
    """Top-level package graph from every static edge except alias edges."""
    groups = _existing_groups()
    graph: dict[str, set[str]] = defaultdict(set)
    for source, target, _ in _all_edges():
        if source in UPWARD_ALIASES:
            continue
        a, b = _group(source), _group(target)
        if a in groups and b in groups and a != b:
            graph[a].add(b)
    return graph


def strongly_connected_components(graph: dict[str, set[str]]) -> set[frozenset[str]]:
    """Components with more than one package (iterative Tarjan)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: set[frozenset[str]] = set()
    counter = 0
    nodes = sorted(set(graph) | {t for targets in graph.values() for t in targets})
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(sorted(graph.get(root, ()))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph.get(child, ())))))
                elif child in on_stack:
                    low[node] = min(low[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = set()
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.add(member)
                    if member == node:
                        break
                if len(component) > 1:
                    found.add(frozenset(component))
    return found


def test_scc_finder_sees_a_known_cycle() -> None:
    graph = {"a": {"b"}, "b": {"c"}, "c": {"a"}, "d": {"a"}}
    assert strongly_connected_components(graph) == {frozenset({"a", "b", "c"})}


def test_package_cycles_only_shrink() -> None:
    """No new or larger import cycle; a cut cycle must update the frozen set."""
    actual = strongly_connected_components(package_graph())
    grown = [
        sorted(component)
        for component in actual
        if not any(component <= known for known in KNOWN_SCCS)
    ]
    assert grown == [], "new or larger import cycle"
    assert actual == KNOWN_SCCS, "a cycle shrank: update KNOWN_SCCS to match"


def test_no_cycle_mixes_core_and_runtime_packages() -> None:
    for component in strongly_connected_components(package_graph()):
        assert component <= CORE_PACKAGES or not component & CORE_PACKAGES, sorted(
            component
        )
