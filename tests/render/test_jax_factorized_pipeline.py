"""Tests for the Kronecker-factorized pipeline integration (MAJ-02 residual).

Pins the numbered-pipeline route for factor-separable GNN specs:

- **Step 11 (render)** — ``render.pomdp_processor`` composes factorised specs
  into a correct joint Kronecker model (per-factor action spaces, product
  action space) without crashing, and ``render.jax.render_gnn_to_jax`` routes
  them to the native factorized generator (sparse mean-field script).
- **Step 12 (execute)** — the rendered script runs standalone and writes
  ``jax_kronecker_factorized_v1`` ``simulation_results.json`` under
  ``GNN_OUTPUT_DIR`` with ``joint_materialized: False``.
- **Step 16 (analysis)** — ``analysis.framework_extractors.extract_jax_data``
  recognises the factorized schema (top-level, nested ``simulation_data``, or
  implementation-directory payloads) and maps per-factor traces into the
  standard analysis fields.

Pure Python — no Julia, no GPU, zero skips.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn.extract.pomdp_extractor import (
    extract_pomdp_from_content,
    extract_pomdp_from_file,
)
from gnn.render.jax import render_gnn_to_jax
from gnn.render.pomdp_contract import build_canonical_pomdp_spec
from gnn.render.pomdp_processor import (
    _factor_action_counts,
    _is_kronecker_factorized_spec,
    pomdp_to_gnn_spec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GNN_FILES = PROJECT_ROOT / "input" / "gnn_files"
SWARM_FILE = GNN_FILES / "multiagent" / "stigmergic_swarm.md"
FLAT_FILE = GNN_FILES / "discrete" / "simple_mdp.md"


def _require_pomdp(state: Any) -> Any:
    """Narrow the Optional parse result to a state space for type-checking."""
    assert state is not None, "extraction must yield a POMDP state space"
    return state


def _load_module(name: str, relative_path: Path) -> Any:
    """Load a scripts/ module (the tests/execute suite's established pattern)."""
    scripts_dir = str(relative_path.parent)
    need_cleanup = scripts_dir not in sys.path
    if need_cleanup:
        sys.path.insert(0, scripts_dir)
    try:
        spec = importlib.util.spec_from_file_location(name, relative_path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if need_cleanup and scripts_dir in sys.path:
            sys.path.remove(scripts_dir)


def _factorized_space(factor_sizes: list[int], t: int = 10) -> Any:
    """Extract the generator's original per-factor matrices before composition."""
    generator = _load_module(
        "pymdp_spec_generator",
        PROJECT_ROOT / "scripts" / "pymdp_spec_generator.py",
    )
    content = generator.generate_factorized_gnn_file(factor_sizes, t)
    return _require_pomdp(extract_pomdp_from_content(content, strict_validation=True))


def _factorized_spec(factor_sizes: list[int], t: int = 10) -> dict[str, Any]:
    """Parse a generated factorized GNN file into a canonical renderer spec."""
    return pomdp_to_gnn_spec(_factorized_space(factor_sizes, t))


def _col_norm(matrix: np.ndarray) -> np.ndarray:
    out = np.asarray(matrix, dtype=np.float64).copy()
    out /= out.sum(axis=0, keepdims=True)
    return out


def _generator_b(raw: Any) -> np.ndarray:
    """The scaling generator writes rows of next states for each action."""
    tensor = np.asarray(raw, dtype=np.float64).transpose(2, 1, 0)
    return tensor / tensor.sum(axis=0, keepdims=True)


def _embedded_factors(script: str) -> dict[str, Any]:
    """Read only constructor literals, leaving the generated code unexecuted."""
    (constructor,) = (
        node
        for node in ast.walk(ast.parse(script))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "FactorizedPOMDP"
    )
    return {
        kw.arg: ast.literal_eval(kw.value)
        for kw in constructor.keywords
        if kw.arg in {"A", "B", "C", "D"}
    }


class TestKroneckerDetection:
    """Spec-level detection of Kronecker-factorized (independent-action) models."""

    def test_factorized_spec_detected(self) -> None:
        pomdp = _factorized_space([3, 4])
        assert _is_kronecker_factorized_spec(pomdp) is True

    @pytest.mark.parametrize("source", [SWARM_FILE, FLAT_FILE])
    def test_non_kronecker_spec_not_detected(self, source: Path) -> None:
        pomdp = _require_pomdp(extract_pomdp_from_file(source, strict_validation=True))
        assert _is_kronecker_factorized_spec(pomdp) is False


class TestProcessorComposition:
    """Step 11 canonical joint composition for factorized specs."""

    def test_joint_shapes_and_action_space(self) -> None:
        spec = _factorized_spec([3, 4], 10)
        initial = spec["initialparameterization"]
        assert np.asarray(initial["A"]).shape == (12, 12)
        assert np.asarray(initial["B"]).shape == (12, 12, 12)
        assert len(initial["C"]) == 12
        assert len(initial["D"]) == 12
        assert spec["model_parameters"]["num_actions"] == 12
        assert spec["model_parameters"]["num_hidden_states"] == 12
        assert spec["matrix_provenance"]["B"]["kronecker_factorized"] is True
        assert spec["matrix_provenance"]["B"]["factor_action_counts"] == [3, 4]

    def test_joint_A_is_kronecker_product(self) -> None:
        pomdp = _factorized_space([3, 4])
        spec = pomdp_to_gnn_spec(pomdp)
        a0 = np.asarray(pomdp.matrices["A_f0"])
        a1 = np.asarray(pomdp.matrices["A_f1"])
        got = np.asarray(spec["initialparameterization"]["A"])
        assert np.allclose(_col_norm(got), _col_norm(np.kron(a0, a1)), atol=1e-10)

    def test_joint_B_is_exact_composition(self) -> None:
        pomdp = _factorized_space([3, 4])
        spec = pomdp_to_gnn_spec(pomdp)
        matrices = pomdp.matrices
        b0 = _generator_b(matrices["B_f0"])
        b1 = _generator_b(matrices["B_f1"])
        got = np.asarray(spec["initialparameterization"]["B"])
        for action in range(12):
            a0i = action % 3
            a1i = (action // 3) % 4
            for state in range(12):
                s0, s1 = state // 4, state % 4
                for previous in range(12):
                    p0, p1 = previous // 4, previous % 4
                    expected = b0[s0, p0, a0i] * b1[s1, p1, a1i]
                    assert np.isclose(got[state, previous, action], expected), (
                        f"B[{state},{previous},{action}] = {got[state, previous, action]} "
                        f"!= {expected}"
                    )

        np.testing.assert_allclose(got.sum(axis=0), 1.0)

    def test_swarm_composition_unchanged(self) -> None:
        pomdp = _require_pomdp(
            extract_pomdp_from_file(SWARM_FILE, strict_validation=True)
        )
        spec = pomdp_to_gnn_spec(pomdp)
        assert spec["model_parameters"]["num_hidden_states"] == 729
        assert spec["model_parameters"]["num_actions"] == 4
        assert np.asarray(spec["initialparameterization"]["B"]).shape == (729, 729, 4)


class TestRenderRouting:
    """Step 11 JAX renderer routing for factorized specs."""

    @pytest.mark.parametrize("passive", [False, True])
    def test_factorized_spec_routes_to_factorized_generator(
        self, tmp_path: Path, passive: bool
    ) -> None:
        space = _factorized_space([3, 4])
        expected = [_generator_b(space.matrices[f"B_f{i}"]) for i in range(2)]
        if passive:
            # Passive dynamics need one action slice, even when the other
            # factor has four actions.
            space.matrices["B_f0"] = expected[0][:, :, 0].tolist()
            expected[0] = expected[0][:, :, :1]
        spec = pomdp_to_gnn_spec(space)
        output = tmp_path / "kronecker_model_jax.py"
        success, message, artifacts = render_gnn_to_jax(spec, output)
        assert success, message
        assert artifacts == [str(output)]
        script = output.read_text()
        assert "run_factorized_active_inference" in script
        assert "jax_kronecker_factorized_v1" in script
        assert "GNN_OUTPUT_DIR" in script
        assert "FactorizedPOMDP" in script
        emitted = _embedded_factors(script)
        for index, transition in enumerate(expected):
            np.testing.assert_allclose(
                emitted["B"][index], transition, rtol=0, atol=1e-15
            )
            for name in ("A", "C", "D"):
                assert emitted[name][index] == space.matrices[f"{name}_f{index}"]

    @pytest.mark.parametrize(
        "order,axes",
        [
            ("next_state_previous_state_action", (0, 1, 2)),
            ("action_next_state_previous_state", (2, 0, 1)),
            ("action_previous_state_next_state", (2, 1, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "override",
        [None, "b_tensor_order_f1", "B_tensor_order_f1", "transition_tensor_order_f1"],
    )
    @pytest.mark.parametrize("size", [2, 3], ids=["switches", "all_axes_stochastic"])
    def test_retained_transitions_reach_sparse_and_joint_models(
        self,
        tmp_path: Path,
        order: str,
        axes: tuple[int, int, int],
        override: str | None,
        size: int,
    ) -> None:
        # Equal-sized axes hide a transpose. Each expected column is P(next | previous, action).
        if size == 2:
            expected = [
                np.array([[[0.75, 0.35], [0.15, 0.9]], [[0.25, 0.65], [0.85, 0.1]]]),
                np.array([[[0.25, 0.8], [0.65, 0.3]], [[0.75, 0.2], [0.35, 0.7]]]),
            ]
        else:
            # Even probability sums cannot identify the correct event axis here.
            n, p, a = np.indices((3, 3, 3))
            probabilities = np.array([0.125, 0.25, 0.625])
            expected = [probabilities[(n + i * p + 2 * a) % 3] for i in (1, 2)]
        space = _factorized_space([size, size])
        space.model_parameters["b_tensor_order"] = order
        if override:
            space.model_parameters[override] = "next_state_previous_state_action"
        for i, tensor in enumerate(expected):
            stored = tensor if override and i == 1 else tensor.transpose(axes)
            space.matrices[f"B_f{i}"] = stored.tolist()
        space.initial_parameterization.update(space.matrices)

        joint = pomdp_to_gnn_spec(space)
        for action in range(size**2):
            np.testing.assert_allclose(
                np.asarray(joint["initialparameterization"]["B"])[:, :, action],
                np.kron(
                    expected[0][:, :, action % size], expected[1][:, :, action // size]
                ),
                rtol=0,
                atol=1e-15,
            )
        for spec in (
            pomdp_to_gnn_spec(space, preserve_discrete_structure=True),
            joint,
            build_canonical_pomdp_spec(joint),
        ):
            before = deepcopy(spec)
            output = tmp_path / "switches.py"
            success, message, artifacts = render_gnn_to_jax(spec, output)
            assert success and artifacts == [str(output)], message
            assert spec == before
            emitted = _embedded_factors(output.read_text())
            np.testing.assert_array_equal(emitted["B"], expected)
            for name in ("A", "C", "D"):
                assert emitted[name] == [
                    space.matrices[f"{name}_f{i}"] for i in range(2)
                ]

    @pytest.mark.parametrize(
        "key,value,expected",
        [
            ("B_f0", [[[0.5, 0.4], [0.3, 0.2]]] * 2, "mass"),
            ("B_f0", [[1.2, 0.3], [-0.2, 0.7]], "nonnegative"),
            ("B_f0", [[True, False], [False, True]], "numeric"),
            ("A_f1", [[0.5, 0.6], [0.4, 0.4]], "mass"),
            ("C_f1", [0.0, float("inf")], "finite"),
            ("D_f1", [0.7, 0.7], "mass"),
            ("D_f2", [0.1, 0.9], "missing matrices"),
        ],
    )
    def test_invalid_retained_factor_fails_before_write(
        self, tmp_path: Path, key: str, value: Any, expected: str
    ) -> None:
        spec = _factorized_spec([2, 2])
        spec["structured_pomdp"]["matrices"][key] = value
        target = tmp_path / "invalid.py"
        ok, reason, files = render_gnn_to_jax(spec, target)
        assert not ok and not files and not target.exists()
        assert expected in reason

    def test_flat_spec_keeps_general_generator(self, tmp_path: Path) -> None:
        pomdp = _require_pomdp(
            extract_pomdp_from_file(FLAT_FILE, strict_validation=True)
        )
        spec = pomdp_to_gnn_spec(pomdp)
        output = tmp_path / "flat_model_jax.py"
        success, message, _ = render_gnn_to_jax(spec, output)
        assert success, message
        script = output.read_text()
        assert "run_factorized_active_inference" not in script


class TestScriptExecution:
    """Step 12: the rendered factorized script writes the v1 schema."""

    def test_rendered_script_executes_and_writes_schema(self, tmp_path: Path) -> None:
        spec = _factorized_spec([2, 2, 2], 5)
        script_path = tmp_path / "binary_factor_model_jax.py"
        success, message, _ = render_gnn_to_jax(spec, script_path)
        assert success, message

        out_dir = tmp_path / "execute_out"
        env = dict(os.environ)
        env["GNN_PROJECT_ROOT"] = str(PROJECT_ROOT)
        env["GNN_OUTPUT_DIR"] = str(out_dir)
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr

        results_file = out_dir / "simulation_results.json"
        assert results_file.exists()
        payload = json.loads(results_file.read_text(encoding="utf-8"))
        assert payload["schema_version"] == "jax_kronecker_factorized_v1"
        assert payload["model_kind"] == "factorized_kronecker"
        assert payload["num_factors"] == 3
        assert payload["num_timesteps"] == 5
        assert payload["model_parameters"]["joint_state_space_size"] == 8
        assert payload["model_parameters"]["joint_materialized"] is False
        assert payload["validation"]["all_valid"] is True
        assert len(payload["beliefs_by_factor"]) == 3
        assert all(len(trace) == 5 for trace in payload["beliefs_by_factor"].values())


class TestAnalysisExtraction:
    """Step 16: analysis consumes the factorized schema."""

    @pytest.fixture()
    def payload(self, tmp_path: Path) -> dict[str, Any]:
        spec = _factorized_spec([3, 4], 10)
        script_path = tmp_path / "gnn_test_analysis_model_jax.py"
        success, _, _ = render_gnn_to_jax(spec, script_path)
        assert success
        out_dir = tmp_path / "gnn_test_analysis_out"
        env = dict(os.environ)
        env["GNN_PROJECT_ROOT"] = str(PROJECT_ROOT)
        env["GNN_OUTPUT_DIR"] = str(out_dir)
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        return dict(
            json.loads(
                (out_dir / "simulation_results.json").read_text(encoding="utf-8")
            )
        )

    def test_top_level_payload(self, payload: dict[str, Any]) -> None:
        from gnn.analysis.framework_extractors import extract_jax_data

        extracted = extract_jax_data(payload)
        assert extracted["schema_version"] == "jax_kronecker_factorized_v1"
        assert extracted["model_kind"] == "factorized_kronecker"
        assert extracted["factors"] == ["factor0", "factor1"]
        assert len(extracted["beliefs"]) == 2
        assert all(len(trace) == 10 for trace in extracted["beliefs"])
        assert extracted["model_parameters"]["joint_state_space_size"] == 12
        assert extracted["model_parameters"]["joint_materialized"] is False
        assert extracted["validation"]["all_valid"] is True

    def test_free_energy_is_per_step_total(self, payload: dict[str, Any]) -> None:
        from gnn.analysis.framework_extractors import extract_jax_data

        extracted = extract_jax_data(payload)
        efe_by_factor = payload["efe_per_factor"]
        expected = [sum(step) for step in zip(*efe_by_factor.values())]
        assert extracted["free_energy"] == expected
        assert len(extracted["free_energy"]) == 10

    def test_nested_simulation_data_dispatch(self, payload: dict[str, Any]) -> None:
        from gnn.analysis.framework_extractors import extract_jax_data

        extracted = extract_jax_data({"simulation_data": payload})
        assert extracted["schema_version"] == "jax_kronecker_factorized_v1"

    def test_implementation_directory_dispatch(
        self, payload: dict[str, Any], tmp_path: Path
    ) -> None:
        from gnn.analysis.framework_extractors import extract_jax_data

        sim_dir = tmp_path / "simulation_data"
        sim_dir.mkdir()
        (sim_dir / "simulation_results.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        extracted = extract_jax_data({"implementation_directory": str(tmp_path)})
        assert extracted["schema_version"] == "jax_kronecker_factorized_v1"
        assert extracted["factors"] == ["factor0", "factor1"]

    def test_pymdp_payload_falls_back(self) -> None:
        from gnn.analysis.framework_extractors import extract_jax_data

        extracted = extract_jax_data(
            {"schema_version": "pymdp_simulation_v1", "beliefs": [0.5], "actions": [0]}
        )
        # The pymdp path returns the flat schema (no schema_version key) and
        # reads beliefs from ``beliefs_by_factor.joint_state``.
        assert "schema_version" not in extracted
        assert extracted["beliefs"] == []
