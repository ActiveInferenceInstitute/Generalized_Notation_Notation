#!/usr/bin/env python3
"""
Kronecker-factorized (MAJ-02) JAX script generation for GNN Step 11.

Extracted from ``render.jax.jax_renderer``.
"""

import math
import re
from typing import Any, Dict, List, Optional

import numpy as np

from gnn.render.pomdp_contract import (
    canonicalise_factor_b,
    canonicalise_pymdp_likelihood_prior,
)

from .jax_spec_extract import _jax_model_name

# --- Kronecker-factorized (MAJ-02) helpers ---

_FACTOR_MATRIX_RE = re.compile(r"^([ABCD])_f(\d+)$")


def _is_factorized_spec(gnn_spec: Dict[str, Any]) -> bool:
    """True when the spec declares per-factor ``A_fN``/``B_fN`` matrices."""
    matrices = (gnn_spec.get("structured_pomdp") or {}).get("matrices") or {}
    letters = [
        match.group(1)
        for key in matrices
        if (match := _FACTOR_MATRIX_RE.match(str(key)))
    ]
    return letters.count("A") >= 2 and letters.count("B") >= 2


def _factor_matrix_groups(
    gnn_spec: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Retain the written factor suffix so order declarations still match."""
    matrices = (gnn_spec.get("structured_pomdp") or {}).get("matrices") or {}
    groups: Dict[str, Dict[str, Any]] = {}
    for key, value in matrices.items():
        match = _FACTOR_MATRIX_RE.match(str(key))
        if not match:
            continue
        letter, index = match.groups()
        groups.setdefault(index, {})[letter] = value
    for index, group in groups.items():
        missing = {"A", "B", "C", "D"} - group.keys()
        if missing:
            raise ValueError(f"Factor f{index} is missing matrices {sorted(missing)}")
    return groups


def _generate_jax_factorized_code(
    gnn_spec: Dict[str, Any], options: Optional[Dict[str, Any]]
) -> str:
    """Generate a standalone sparse Kronecker-factorized JAX script."""
    groups = _factor_matrix_groups(gnn_spec)
    if not groups:
        raise ValueError("No complete per-factor A/B/C/D groups found")
    model_name = _jax_model_name(gnn_spec, "GNNModel")
    safe_model_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("._")

    a_lists: List[Any] = []
    b_lists: List[Any] = []
    c_lists: List[Any] = []
    d_lists: List[Any] = []
    for index in sorted(groups, key=int):
        group = groups[index]
        # Validate each factor locally and keep the authored A and D decimals.
        likelihood, preferences, _ = canonicalise_pymdp_likelihood_prior(group, {})
        b_canonical = canonicalise_factor_b(
            gnn_spec, f"B_f{index}", num_states=likelihood.shape[1]
        )
        a_lists.append(np.asarray(group["A"], dtype=np.float64).tolist())
        b_lists.append(b_canonical.tolist())
        c_lists.append(preferences.tolist())
        d_lists.append(np.asarray(group["D"], dtype=np.float64).flatten().tolist())

    model_params = gnn_spec.get("model_parameters", {}) or {}
    num_timesteps = int(
        model_params.get("num_timesteps")
        or gnn_spec.get("initialparameterization", {}).get("num_timesteps")
        or 20
    )
    seed = int((options or {}).get("seed", 42))
    action_precision = float((options or {}).get("action_precision", 4.0))

    joint_size = math.prod(len(factor[0]) for factor in a_lists)

    # nosec
    code = f'''#!/usr/bin/env python3
"""
Kronecker-factorized JAX active inference for: {model_name}

Generated from a GNN specification (roadmap MAJ-02). This script runs sparse
mean-field active inference over per-factor matrices — the joint state space
({joint_size} states) is reported in the results but never allocated. It
requires ``jax`` and ``numpy`` and the GNN repository on the path.

Results are written as ``simulation_results.json`` (schema
``jax_kronecker_factorized_v1``) under ``GNN_OUTPUT_DIR`` (Step 12 sets it
for the ``jax`` framework; defaults to a local output path otherwise).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository root resolution (prefer GNN_PROJECT_ROOT; else walk upwards)
# ---------------------------------------------------------------------------
_gnn_root = os.environ.get("GNN_PROJECT_ROOT")
if _gnn_root:
    _repo = Path(_gnn_root).resolve()
    sys.path.insert(0, str(_repo / "src"))
else:
    _cur = Path(__file__).resolve().parent
    _found = None
    for _ in range(24):
        if (_cur / "pyproject.toml").is_file() and (_cur / "src").is_dir():
            _found = _cur
            break
        if _cur.parent == _cur:
            break
        _cur = _cur.parent
    if _found is None:
        print(
            "ERROR: Cannot locate GNN repository root. Run via the pipeline "
            "execute step, or set GNN_PROJECT_ROOT to the checkout root.",
            file=sys.stderr,
        )
        sys.exit(1)
    sys.path.insert(0, str(_found / "src"))

from gnn.execute.jax.kronecker_factorized import (  # noqa: E402
    FactorizedPOMDP,
    run_factorized_active_inference,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    """Run sparse mean-field active inference for the embedded factor model."""
    model = FactorizedPOMDP(
        A={a_lists!r},
        B={b_lists!r},
        C={c_lists!r},
        D={d_lists!r},
        T={num_timesteps},
        seed={seed},
        action_precision={action_precision},
    )
    results = run_factorized_active_inference(model)

    out_dir = Path(
        os.environ.get(
            "GNN_OUTPUT_DIR",
            "output/jax_simulations/{safe_model_name}/simulation_data",
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "simulation_results.json"
    results_path.write_text(json.dumps(results, indent=2, default=str))

    logger.info("Simulation completed successfully")
    logger.info("  framework:    %s", results.get("framework"))
    logger.info("  model_kind:   %s", results.get("model_kind"))
    logger.info("  num_factors:  %s", results.get("num_factors"))
    logger.info("  joint_states: %s", results.get("model_parameters", {{}}).get("joint_state_space_size"))
    logger.info("  timesteps:    %s", results.get("num_timesteps"))
    logger.info("  results:      %s", results_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
    return code
