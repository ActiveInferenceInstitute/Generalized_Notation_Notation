"""Versioned, structure-preserving scientific execution contracts.

These contracts are opt-in semantic declarations, independent of model names.
A backend must implement the whole contract; ordinary flat POMDP adapters may
not silently consume one. Values are validated, never repaired or normalized.
"""

from typing import Any

import numpy as np

from gnn.render.pomdp_contract import declares_thrml_coupled_agents

CONTRACTS = ("block_reset_v1", "timed_soft_controller_v1", "episodic_contingent_v1")

#: Frame capability markers for source-declared finite controls.  These sit
#: deliberately outside ``CONTRACTS``: a specification cannot opt into one by
#: declaring ``execution_contract``.  They record that a frame's adapter
#: executes the finite controls the source already carries in
#: ``initialparameterization["cpomdp_control"]``.
CONTROL_CONTRACTS = ("cpomdp_control_v1",)

#: Every capability refusal starts with this prefix (``unsupported-<class>:``).
UNSUPPORTED_PREFIX = "unsupported-"

#: Declared capability-refusal classes. A class is registered here before it is
#: emitted, so the taxonomy is readable in one place and
#: ``tests/render/test_pymdp_fallback_refusal.py`` can pin both directions:
#: nothing is emitted undeclared, and nothing is declared that no code emits.
#: Each entry is the ``<class>`` in ``unsupported-<class>: <detail>``.
REFUSAL_CLASSES = (
    "action-composition",
    "action-likelihood",
    "agent-action-composition",
    "bnlearn",
    "composition",
    "continuous-state",
    "cpomdp-control",
    "discopy-connections",
    "discrete-state",
    "execution-contract",
    "factored-continuous",
    "nonstationary",
    "planning",
    "pomdp-extraction",
    "rxinfer",
    "thrml",
    "timed-categorical",
)


def refusal_class(message: object) -> str | None:
    """The declared class of a typed capability refusal, or ``None``.

    Returns the ``<class>`` from ``unsupported-<class>:`` only when it is
    declared in :data:`REFUSAL_CLASSES`. An unregistered class is not accepted
    silently: a refusal that nothing declared is the defect this taxonomy
    exists to prevent.
    """
    if not isinstance(message, str) or not message.startswith(UNSUPPORTED_PREFIX):
        return None
    head, separator, _detail = message[len(UNSUPPORTED_PREFIX) :].partition(":")
    if not separator:
        return None
    declared = head.strip()
    return declared if declared in REFUSAL_CLASSES else None


def is_unsupported_message(message: object) -> bool:
    """Whether a renderer message is a typed capability refusal.

    Refusals are classified by their ``unsupported-<class>:`` prefix, the same
    convention every registry-declared gap uses, so a new typed refusal is
    classified without touching the dispatch table.  An untagged failure
    message stays a failure.
    """
    return str(message).startswith(UNSUPPORTED_PREFIX)


def execution_contract(spec: object) -> str | None:
    """Return an explicitly declared execution contract, including unknown versions."""
    if not isinstance(spec, dict):
        return None
    parameters = spec.get("model_parameters") or {}
    if not isinstance(parameters, dict):
        raise ValueError("model_parameters must be a mapping")
    value = parameters.get("execution_contract")
    return str(value) if value is not None else None


def unsupported_contract(spec: object, framework: str) -> str | None:
    """Fail closed for unknown versions and backends lacking full semantics."""
    from gnn.render.framework_registry import FRAMEWORK_REGISTRY

    if not isinstance(spec, dict):
        return None
    if "timed_categorical" in spec:
        if framework != "rxinfer":
            return f"unsupported-timed-categorical: {framework} cannot execute timed parents"
        if spec.keys() - {"timed_categorical", "model_name", "source_file"}:
            return "unsupported-composition: timed categorical trace must stand alone"
        return None
    declared_controls = any(
        isinstance(initial, dict)
        and ("cpomdp_control" in initial or "cpomdp_search" in initial)
        for initial in (
            spec.get("initialparameterization"),
            spec.get("initial_parameterization"),
        )
    )
    # The frame's own declared contracts answer the control question: a frame
    # that declares a control contract executes source-declared finite
    # controls, every other frame refuses them rather than dropping them.
    supported = FRAMEWORK_REGISTRY.get(framework, {}).get("execution_contracts", ())
    if declared_controls and not set(supported).intersection(CONTROL_CONTRACTS):
        return f"unsupported-cpomdp-control: {framework} cannot execute source-declared finite controls"
    if declares_thrml_coupled_agents(spec) and "thrml_two_agent_v1" not in supported:
        return f"unsupported-thrml: {framework} cannot execute source-declared two-agent smoothing"
    contract = execution_contract(spec)
    if contract is not None and (
        contract not in CONTRACTS or contract not in supported
    ):
        return f"unsupported-execution-contract: {framework} cannot execute {contract}"
    if contract is None:
        from gnn.render.planning_admission import unsupported_planning

        return unsupported_planning(spec, framework)
    return None


def validate_run_parameters(contract: str, params: dict[str, Any]) -> None:
    """Reject lossy run counts/seeds and incomplete blocks without coercion."""
    for key in ("seed", "num_timesteps", "num_fast_transitions"):
        if key in params:
            value = params[key]
            if type(value) is not int or value < (0 if key == "seed" else 1):
                raise ValueError(f"{key} must be an integer in its valid range")
    if contract == "block_reset_v1" and params.get("num_timesteps", 20) % 5:
        raise ValueError("block_reset_v1 requires complete five-observation blocks")


def contract_payload(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize component matrices without forming a flat world."""
    from gnn.render.pomdp_contract import DECLARED_PROBABILITY_MASS_ATOL

    contract = execution_contract(spec)
    if contract not in CONTRACTS:
        raise ValueError(f"unsupported-execution-contract: {contract}")
    params = dict(spec.get("model_parameters") or {})
    validate_run_parameters(contract, params)
    if params.get("b_tensor_order") != "next_state_previous_state_action":
        raise ValueError(
            "Execution contracts require explicit canonical b_tensor_order"
        )
    raw = {
        **(spec.get("initialparameterization") or {}),
        **((spec.get("structured_pomdp") or {}).get("matrices") or {}),
    }
    matrices: dict[str, Any] = {}

    def array(name: str, probability: bool = False, vector: bool = False) -> np.ndarray:
        if name not in raw:
            raise ValueError(f"Missing execution contract parameter {name}")
        value = np.asarray(raw[name], dtype=float)
        if vector:
            value = value.reshape(-1)
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite")
        if probability and (
            np.any(value < 0)
            or not np.allclose(
                value.sum(axis=0), 1, rtol=0, atol=DECLARED_PROBABILITY_MASS_ATOL
            )
        ):
            raise ValueError(f"{name} probability mass must be one and nonnegative")
        matrices[name] = value.tolist()
        return value

    def level(suffix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a = array(f"A_{suffix}", True)
        b = array(f"B_{suffix}", True)
        c = array(f"C_{suffix}", vector=True)
        d = array(f"D_{suffix}", True, True)
        if b.ndim == 2:
            b = b[:, :, None]
            matrices[f"B_{suffix}"] = b.tolist()
        if (
            a.ndim != 2
            or b.ndim != 3
            or b.shape[:2] != (d.size, d.size)
            or a.shape != (c.size, d.size)
            or b.shape[2] < 1
        ):
            raise ValueError(f"Inconsistent dimensions for {suffix}")
        return a, b, c, d

    if contract == "block_reset_v1":
        a, b, c, d = level("level1")
        a2, b2, c2, d2 = level("level2")
        if a2.shape[0] != d.size or b2.shape[2] != 1:
            raise ValueError(
                "Block reset requires a lower-state prior map and passive context"
            )
        if not np.allclose(d, a2 @ d2, atol=DECLARED_PROBABILITY_MASS_ATOL, rtol=0):
            raise ValueError("D_level1 must be the derived context mixture")
        if params.get("timescale_ratio") != 5:
            raise ValueError("block_reset_v1 requires five observations per block")
    elif contract == "timed_soft_controller_v1":
        levels = [level(f"level{k}") for k in range(3)]
        a0, _, _, d0 = levels[0]
        a1, _, _, d1 = levels[1]
        a2, _, _, d2 = levels[2]
        m10, m21, n21 = array("M10"), array("M21"), array("N21", True)
        if (
            a1.shape[0] != d0.size
            or a2.shape[0] != d1.size
            or m10.shape != (a0.shape[0], d1.size)
            or m21.shape != (a1.shape[0], d2.size)
            or n21.shape != (d1.size, d2.size)
        ):
            raise ValueError(
                "Inconsistent cross-level message/preference map dimensions"
            )
        if not np.allclose(d1, n21 @ d2, atol=DECLARED_PROBABILITY_MASS_ATOL, rtol=0):
            raise ValueError("D_level1 must equal N21 D_level2")
        if any(
            params.get(k) != 10 for k in ("timescale_ratio_1_0", "timescale_ratio_2_1")
        ):
            raise ValueError(
                "timed_soft_controller_v1 requires 10/100 transition clocks"
            )
        if np.any(a1 <= 0) or np.any(a2 <= 0):
            raise ValueError("Soft-message likelihoods must be strictly positive")
    else:
        al = array("A_loc", True)
        ar = array("A_rew", True)
        bl = array("B_loc", True)
        bc = array("B_ctx", True)
        dl = array("D_loc", True, True)
        dc = array("D_ctx", True, True)
        cl = array("C_loc", vector=True)
        cr = array("C_rew", vector=True)
        terminal = params.get("terminal_locations")
        if isinstance(terminal, str):
            import json

            terminal = json.loads(terminal)
        params["terminal_locations"] = terminal
        if (
            not isinstance(terminal, (list, tuple))
            or not terminal
            or any(type(x) is not int or x < 0 or x >= dl.size for x in terminal)
        ):
            raise ValueError(
                "terminal_locations must declare valid absorbing location indices"
            )
        if (
            al.shape != (dl.size, dl.size)
            or not np.array_equal(al, np.eye(dl.size))
            or ar.shape != (cr.size, dl.size, dc.size)
            or bl.ndim != 3
            or bl.shape[:2] != (dl.size, dl.size)
            or cl.shape != (dl.size,)
        ):
            raise ValueError(
                "Episodic contract requires observed locations and factored reward likelihood"
            )
        if bc.ndim == 3 and bc.shape[2] == 1:
            bc = bc[:, :, 0]
        if not np.array_equal(bc, np.eye(dc.size)):
            raise ValueError("Episodic context must remain fixed")
        if np.any(cl != 0):
            raise ValueError(
                "episodic_contingent_v1 scores C_rew only; C_loc must be zero"
            )
        for loc in terminal:
            if not np.array_equal(
                bl[:, loc, :],
                np.repeat(np.eye(dl.size)[:, loc, None], bl.shape[2], axis=1),
            ):
                raise ValueError(
                    "Terminal locations must be absorbing for every action"
                )
        if params.get("policy_horizon") != 2:
            raise ValueError("episodic_contingent_v1 requires two action transitions")
    return {"execution_contract": contract, "matrices": matrices, "parameters": params}


def generate_contract_script(
    spec: dict[str, Any], options: dict[str, Any] | None
) -> str:
    """Emit a thin runnable JAX driver with source-bound validated parameters."""
    import json

    payload = contract_payload(spec)
    opts = options or {}
    for key in ("seed", "num_fast_transitions", "num_timesteps"):
        if key in opts:
            payload["parameters"][key] = opts[key]
    validate_run_parameters(payload["execution_contract"], payload["parameters"])
    return f"""# Generated structure-preserving JAX execution contract.
import json
import os
import sys
from pathlib import Path
if os.environ.get("GNN_PROJECT_ROOT"):
    sys.path.insert(0, str(Path(os.environ["GNN_PROJECT_ROOT"]) / "src"))
from gnn.execute.jax.semantic_runner import run_contract
PAYLOAD = json.loads({json.dumps(payload)!r})
if __name__ == "__main__":
    result = run_contract(PAYLOAD)
    out = Path(os.environ.get("GNN_OUTPUT_DIR", os.environ.get("JAX_OUTPUT_DIR", ".")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "simulation_results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
"""
