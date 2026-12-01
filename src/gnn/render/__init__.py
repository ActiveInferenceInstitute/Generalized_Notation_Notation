#!/usr/bin/env python3
"""
Render Module

This module provides rendering capabilities for GNN specifications to various
target languages and simulation environments.

Importing ``gnn.render`` is light (PEP 562 lazy re-exports): no renderer and
no NumPy load until a name is used. ``from gnn.render import X`` imports only
the submodule that owns ``X``, and ``gnn.render.<submodule>`` attribute access
imports that submodule on first use. The leaves that describe the frameworks
(``gnn.render.framework_registry``, ``gnn.render.admission``) therefore import
without the render stack; ``gnn.capabilities`` reads them that way.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from gnn import __version__

if TYPE_CHECKING:
    # Static re-export surface for type checkers: mirrors the eager imports
    # this package used to execute, without running them at import time.
    from .activeinference_jl import render_gnn_to_activeinference_jl
    from .discopy import render_gnn_to_discopy
    from .framework_registry import get_supported_frameworks
    from .generators import (
        generate_activeinference_jl_code,
        generate_discopy_code,
        generate_pymdp_code,
        generate_rxinfer_code,
    )
    from .numpyro import render_gnn_to_numpyro
    from .pomdp_processor import POMDPRenderProcessor, process_pomdp_for_frameworks
    from .processor import (
        find_render_artifact,
        get_available_renderers,
        get_module_info,
        process_render,
        render_gnn_spec,
        render_processing_succeeded,
    )
    from .pymdp import render_gnn_to_pymdp
    from .pymdp.pymdp_renderer import PyMDPRenderer
    from .pytorch import render_gnn_to_pytorch
    from .render import main
    from .rxinfer import render_gnn_to_rxinfer
    from .stan import render_stan

#: Re-exported name -> owning submodule (relative to this package). Resolving
#: a name imports only that submodule.
_EXPORT_MAP: dict[str, str] = {
    "render_gnn_to_activeinference_jl": "activeinference_jl",
    "render_gnn_to_discopy": "discopy",
    "get_supported_frameworks": "framework_registry",
    "generate_activeinference_jl_code": "generators",
    "generate_discopy_code": "generators",
    "generate_pymdp_code": "generators",
    "generate_rxinfer_code": "generators",
    "render_gnn_to_numpyro": "numpyro",
    "POMDPRenderProcessor": "pomdp_processor",
    "process_pomdp_for_frameworks": "pomdp_processor",
    "find_render_artifact": "processor",
    "get_available_renderers": "processor",
    "get_module_info": "processor",
    "process_render": "processor",
    "render_gnn_spec": "processor",
    "render_processing_succeeded": "processor",
    "render_gnn_to_pymdp": "pymdp",
    "PyMDPRenderer": "pymdp.pymdp_renderer",
    "render_gnn_to_pytorch": "pytorch",
    "render_gnn_to_rxinfer": "rxinfer",
    "render_stan": "stan",
    # CLI entry, exposed as an attribute for tests and ``python -m`` callers.
    "main": "render",
}


def __getattr__(name: str) -> Any:
    """Resolve a re-exported name or a submodule on first access (PEP 562).

    A re-exported name imports its owning submodule and is cached in the
    module globals. Any other public name that is a submodule of this package
    imports that submodule, as ``gnn.render.<submodule>`` resolved when every
    renderer was imported eagerly. An ImportError raised while importing an
    owning submodule propagates unchanged.
    """
    from importlib import import_module

    module_name = _EXPORT_MAP.get(name)
    if module_name is not None:
        value = getattr(import_module(f".{module_name}", __name__), name)
        globals()[name] = value
        return value
    if not name.startswith("_"):
        from importlib.util import find_spec

        if find_spec(f"{__name__}.{name}") is not None:
            return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the lazy re-exports in ``dir(gnn.render)``."""
    return sorted(set(globals()) | set(_EXPORT_MAP))


class JAXRenderer:
    """Facade over ``render_gnn_to_jax`` exposed as a class for callers that
    want polymorphic dispatch. The real rendering work is in
    ``render/jax/jax_renderer.py`` — this class forwards ``render`` to it."""

    def render(
        self,
        spec: Dict[str, Any],
        output_path: Path,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str, List[str]]:
        """Render operation."""
        from .jax.jax_renderer import render_gnn_to_jax

        return render_gnn_to_jax(spec, output_path, options)


def validate_render(result: Any, framework: Any = None) -> Any:
    """Validate render output.

    Args:
        result: The render result to validate.
        framework: Optional framework name for framework-specific validation.

    Returns:
        True if validation passes.

    Raises:
        ValueError: If validation fails.
    """
    if result is None:
        raise ValueError("Render result is None")
    if isinstance(result, str) and len(result) == 0:
        raise ValueError("Render result is empty string")
    return True


__all__: list[Any] = [
    # Core functions
    "process_render",
    "render_gnn_spec",
    "get_module_info",
    "get_available_renderers",
    # Generator functions
    "generate_pymdp_code",
    "generate_rxinfer_code",
    "generate_activeinference_jl_code",
    "generate_discopy_code",
    # Specific renderer functions
    "render_gnn_to_pymdp",
    "render_gnn_to_rxinfer",
    "render_gnn_to_discopy",
    "render_gnn_to_activeinference_jl",
    "render_gnn_to_pytorch",
    "render_gnn_to_numpyro",
    "render_stan",
    # Renderer classes
    "PyMDPRenderer",
    "JAXRenderer",
    # POMDP processing
    "POMDPRenderProcessor",
    "process_pomdp_for_frameworks",
    # Utility functions
    "find_render_artifact",
    "render_processing_succeeded",
    "get_supported_frameworks",
    "validate_render",
]


FEATURES: dict[str, Any] = {
    "pymdp_rendering": True,
    "rxinfer_rendering": True,
    "activeinference_jl_rendering": True,
    "discopy_rendering": True,
    "jax_rendering": True,
    "pytorch_rendering": True,
    "numpyro_rendering": True,
    "stan_rendering": True,
    "mcp_integration": True,
    "pomdp_processing": True,
    "state_space_extraction": True,
    "modular_injection": True,
    "framework_specific_outputs": True,
    "structured_documentation": True,
}
