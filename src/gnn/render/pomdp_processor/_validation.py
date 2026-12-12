#!/usr/bin/env python3
"""Compatibility-validation mixin for the POMDP render processor."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

from gnn.render.pomdp_contract import (
    ModelKind,
    declares_thrml_coupled_agents,
    detect_model_kinds,
    detect_pomdp_space_model_kind,
    detect_pomdp_space_model_kinds,
    pymdp_nonstationary_transition,
    unsupported_composition_reason,
    unsupported_nonstationary_reason,
)

from ._support import _POMDPProcessorSupportMixin

if TYPE_CHECKING:
    from gnn.extract.pomdp_extractor import POMDPStateSpace


class _CompatibilityValidationMixin(_POMDPProcessorSupportMixin):
    def _validate_pomdp_framework_compatibility(
        self, pomdp_space: "POMDPStateSpace", framework: str
    ) -> Dict[str, Any]:
        """
        Validate that POMDP is compatible with target framework.

        Args:
            pomdp_space: POMDP state space data
            framework: Target framework name

        Returns:
            Validation result dictionary
        """
        from gnn.render.execution_contracts import (
            execution_contract,
            unsupported_contract,
        )
        from gnn.render.framework_registry import supports_render_dimension

        semantic_spec = {
            "model_parameters": pomdp_space.model_parameters or {},
            "initialparameterization": pomdp_space.initial_parameterization or {},
        }
        reason = unsupported_contract(semantic_spec, framework)
        if (
            execution_contract(semantic_spec) is not None
            or declares_thrml_coupled_agents(semantic_spec)
            or reason is not None
        ):
            return {
                "compatible": reason is None,
                "unsupported": reason is not None,
                "reason": reason,
                "warnings": [],
            }

        config = self.framework_configs[framework]
        warnings: list[Any] = []

        # A composed spec declares more than one render family (e.g. a
        # linear-Gaussian F/H/Q/R block alongside nr_agents > 1). Rendering
        # the single-winner kind would silently drop the other family, so
        # every framework refuses a composed continuous spec with an explicit
        # unsupported-composition receipt — the same unsupported accounting
        # structural wrappers get, never a silent wrong-family render.
        kinds = detect_pomdp_space_model_kinds(pomdp_space)
        factored_continuous = kinds == frozenset(
            {ModelKind.FACTORED, ModelKind.CONTINUOUS}
        )
        if kinds == frozenset({ModelKind.MULTI_AGENT, ModelKind.CONTINUOUS}):
            from gnn.extract.continuous_spec import JOINT_GAUSSIAN_CONTRACT
            from gnn.extract.joint_gaussian_spec import extract_joint_gaussian_spec
            from gnn.render.multi_agent_continuous import (
                extract_multi_agent_continuous_specs,
            )

            source = {
                "initialparameterization": pomdp_space.initial_parameterization,
                "model_parameters": pomdp_space.model_parameters,
            }
            joint = (pomdp_space.model_parameters or {}).get(
                "agent_coupling"
            ) == JOINT_GAUSSIAN_CONTRACT
            composition = "joint_gaussian" if joint else "independent_agents"
            if not supports_render_dimension(
                framework, "continuous_composition", composition
            ):
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": f"unsupported-composition: {framework} does not render {composition} continuous agents",
                    "warnings": warnings,
                }
            try:
                if joint:
                    extract_joint_gaussian_spec(source)
                else:
                    extract_multi_agent_continuous_specs(source)
            except ValueError as exc:
                if not str(exc).startswith("unsupported-composition:"):
                    raise
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": str(exc),
                    "warnings": warnings,
                }
            return {"compatible": True, "reason": None, "warnings": warnings}
        if (
            ModelKind.CONTINUOUS in kinds
            and len(kinds) > 1
            and not factored_continuous
            and not supports_render_dimension(
                framework, "mixed_family_composition", "whole"
            )
        ):
            return {
                "compatible": False,
                "unsupported": True,
                "reason": unsupported_composition_reason(kinds),
                "warnings": warnings,
            }
        if factored_continuous:
            # Per-factor LGSSM composition: frames declaring the
            # factored-continuous composition (JAX's per-factor path) render
            # it; every other framework is refused rather than silently
            # rendered as one flat LGSSM.
            if not supports_render_dimension(
                framework, "continuous_composition", "factored"
            ):
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": (
                        "unsupported-factored-continuous: "
                        f"{config.get('name', framework)} renders the flat "
                        "linear-Gaussian family only; per-factor compositions "
                        "are refused rather than silently rendered flat"
                    ),
                    "warnings": warnings,
                }
            return {"compatible": True, "reason": None, "warnings": warnings}

        # A nonstationary spec declares time-indexed (B_t) or regime-switched
        # (B_regime + b_regime_schedule) transitions. Only frames declaring
        # the nonstationary dynamic execute the switching semantics (pymdp,
        # per-step Agent rebuild); every other framework renders one static
        # transition tensor and is refused with an explicit receipt instead
        # of silently rendering static dynamics.
        if ModelKind.NONSTATIONARY in kinds and not supports_render_dimension(
            framework, "dynamics", "nonstationary"
        ):
            return {
                "compatible": False,
                "unsupported": True,
                "reason": unsupported_nonstationary_reason(kinds),
                "warnings": warnings,
            }

        if getattr(pomdp_space, "model_kind", "discrete") == "continuous":
            # The declaration is the gate, not the registry-level flag: a
            # frame's ``state_space`` omitting ``continuous`` is what makes a
            # continuous model first-class unsupported.  The flag and the
            # declaration are pinned equal by a conformance test.
            if not supports_render_dimension(framework, "state_space", "continuous"):
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": (
                        "unsupported-continuous-state: continuous-state model: "
                        f"{config.get('name', framework)} supports discrete "
                        "POMDPs only"
                    ),
                    "warnings": warnings,
                }
            matrices = getattr(pomdp_space, "matrices", None) or {}
            missing = [
                key
                for key in ("F", "H", "Q", "R", "prior_mean", "prior_cov")
                if key not in matrices
            ]
            if missing:
                return {
                    "compatible": False,
                    "reason": f"Missing continuous parameters: {missing}",
                    "warnings": warnings,
                }
            return {"compatible": True, "reason": None, "warnings": warnings}

        # Structural wrapper specs (e.g. Markov-blanket patterns) declare
        # boundary structure only — no discrete A/B/C/D[/E] and no continuous
        # F/H/Q/R parameterization. They are render-only / informational:
        # reported unsupported like a categorical backend facing a continuous
        # model, never forced through a discrete render that would fail on
        # missing matrices.
        if detect_pomdp_space_model_kind(pomdp_space) is ModelKind.STRUCTURAL:
            return {
                "compatible": False,
                "unsupported": True,
                "reason": (
                    "structural-spec: no renderable form — declares boundary "
                    "structure only (no discrete A/B/C/D[/E] and no "
                    "continuous F/H/Q/R parameterization)"
                ),
                "warnings": warnings,
            }

        # Frames whose ``state_space`` declaration omits ``discrete`` carry no
        # A/B/C/D[/E] machinery: a discrete POMDP is first-class unsupported
        # for them — never recorded as a failed render, and never forced
        # through a renderer that would refuse it anyway.
        if not supports_render_dimension(framework, "state_space", "discrete"):
            return {
                "compatible": False,
                "unsupported": True,
                "reason": (
                    "unsupported-discrete-state: discrete POMDP: "
                    f"{config.get('name', framework)} supports continuous "
                    "linear-Gaussian models only"
                ),
                "warnings": warnings,
            }

        if framework == "pymdp" and ModelKind.NONSTATIONARY in kinds:
            try:
                pymdp_nonstationary_transition(
                    {
                        **(pomdp_space.initial_parameterization or {}),
                        **(pomdp_space.matrices or {}),
                    }
                )
            except ValueError as error:
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": str(error),
                    "warnings": warnings,
                }

        # Check required matrices are present, allowing factored matrices when
        # they can be composed into a canonical execution contract.
        missing_matrices: list[Any] = []
        required_matrices = cast(list[str], config["requires_matrices"])
        for required_matrix in required_matrices:
            if not self._has_matrix_or_factored_matrix(pomdp_space, required_matrix):
                missing_matrices.append(required_matrix)

        if missing_matrices:
            return {
                "compatible": False,
                "reason": f"Missing required matrices: {missing_matrices}",
                "warnings": warnings,
            }

        if framework == "pymdp" and ModelKind.NONSTATIONARY not in kinds:
            try:
                self._build_canonical_initialparameterization(pomdp_space)
            except ValueError as exc:
                return {"compatible": False, "reason": str(exc), "warnings": warnings}

        if framework == "bnlearn":
            from gnn.render.bnlearn.source_program import require_joint_tables

            try:
                require_joint_tables(
                    {
                        **(pomdp_space.initial_parameterization or {}),
                        **(pomdp_space.matrices or {}),
                    }
                )
            except ValueError as exc:
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": str(exc),
                    "warnings": warnings,
                }

        if framework == "thrml" and any(
            key.startswith("B_") for key in (pomdp_space.matrices or {})
        ):
            # Named factored tables can be perfectly valid POMDPs yet outside
            # stock Gibbs support. Use the renderer's own bounded composition
            # and support checks before promising compatibility or writing files.
            from gnn.render.thrml import UnsupportedTHRMLModel, build_thrml_payload

            try:
                source = self._pomdp_to_gnn_spec(
                    pomdp_space, preserve_discrete_structure=True
                )
                build_thrml_payload(source)
            except UnsupportedTHRMLModel as exc:
                return {
                    "compatible": False,
                    "unsupported": True,
                    "reason": f"unsupported-thrml: {exc}",
                    "warnings": warnings,
                }
            except ValueError as exc:
                return {"compatible": False, "reason": str(exc), "warnings": warnings}

        # Framework-specific checks
        if framework == "rxinfer" and not config["supports_multi_modality"]:
            if pomdp_space.num_observations > 1:  # This is a simplistic check
                warnings.append(f"{framework} has limited multi-modality support")

        # Check dimension limits
        max_reasonable_dim = 100  # Reasonable limit for most frameworks
        if (
            pomdp_space.num_states > max_reasonable_dim
            or pomdp_space.num_observations > max_reasonable_dim
            or pomdp_space.num_actions > max_reasonable_dim
        ):
            warnings.append("Large state spaces may cause performance issues")

        return {"compatible": True, "reason": None, "warnings": warnings}

    def _has_matrix_or_factored_matrix(
        self, pomdp_space: "POMDPStateSpace", matrix_name: str
    ) -> bool:
        """Return whether matrix or factored matrix."""
        matrices = getattr(pomdp_space, "matrices", None) or {}
        if matrix_name in matrices:
            return True
        if matrix_name == "B" and self._time_indexed_transition_key(matrices):
            return True
        return any(key.startswith(f"{matrix_name}_") for key in matrices)

    def _time_indexed_transition_key(self, matrices: Dict[str, Any]) -> Optional[str]:
        """Return the single supported time-indexed transition tensor key."""
        if "B_t" in matrices:
            return "B_t"
        time_keys = sorted(
            key for key in matrices if key.startswith("B_t") and key[3:].isdigit()
        )
        if len(time_keys) == 1:
            return time_keys[0]
        return None

    def _validate_state_spaces_in_spec(
        self, gnn_spec: Dict[str, Any], framework: str
    ) -> Dict[str, Any]:
        """
        Validate that state spaces are present in GNN spec.

        Args:
            gnn_spec: GNN specification dictionary
            framework: Target framework name

        Returns:
            Validation result dictionary
        """
        warnings: list[Any] = []
        from gnn.render.execution_contracts import contract_payload, execution_contract

        if execution_contract(gnn_spec) is not None:
            try:
                contract_payload(gnn_spec)
            except (ValueError, TypeError) as exc:
                return {
                    "valid": False,
                    "critical": True,
                    "reason": str(exc),
                    "warnings": [],
                }
            return {"valid": True, "critical": False, "warnings": []}
        initial_params = gnn_spec.get("initialparameterization", {})
        config = self.framework_configs[framework]

        if gnn_spec.get("model_kind") == "continuous":
            # Linear-Gaussian contract: compatibility (incl. the F/H/Q/R
            # presence check) was already decided per framework upstream.
            return {"valid": True, "critical": False, "warnings": warnings}

        if framework in {"rxinfer", "activeinference_jl"}:
            from gnn.render.multi_agent_common import (
                has_native_multi_agent_structure,
                validate_native_agent_groups,
            )

            if has_native_multi_agent_structure(gnn_spec):
                try:
                    validate_native_agent_groups(gnn_spec)
                except (ValueError, TypeError) as exc:
                    return {
                        "valid": False,
                        "critical": True,
                        "reason": str(exc),
                        "warnings": warnings,
                    }
                return {"valid": True, "critical": False, "warnings": warnings}

        # Check required matrices
        transition = None
        if framework == "pymdp" and ModelKind.NONSTATIONARY in detect_model_kinds(
            gnn_spec
        ):
            try:
                transition = pymdp_nonstationary_transition(initial_params)
            except ValueError as error:
                return {
                    "valid": False,
                    "critical": True,
                    "reason": str(error),
                    "warnings": warnings,
                }
        missing_required: list[Any] = []
        required_matrices = cast(list[str], config["requires_matrices"])
        for required_matrix in required_matrices:
            if required_matrix in initial_params or (
                required_matrix == "B" and transition
            ):
                continue
            missing_required.append(required_matrix)

        if missing_required:
            return {
                "valid": False,
                "critical": True,
                "reason": f"Missing required matrices: {missing_required}",
                "warnings": warnings,
            }

        # Check optional matrices
        optional_matrices = cast(list[str], config.get("optional_matrices", []))
        for optional_matrix in optional_matrices:
            if optional_matrix not in initial_params:
                warnings.append(f"Optional matrix {optional_matrix} not found")

        return {"valid": True, "critical": False, "warnings": warnings}

    def _validate_state_spaces_in_script(
        self, script_path: Path, gnn_spec: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Validate that state spaces are present in generated script.

        Args:
            script_path: Path to generated script
            gnn_spec: Original GNN specification

        Returns:
            Validation result dictionary
        """
        warnings: list[Any] = []

        try:
            with open(script_path, encoding="utf-8") as f:
                script_content = f.read()

            initial_params = gnn_spec.get("initialparameterization", {})

            # Check if matrices are referenced in script
            for matrix_name in ["A", "B", "C", "D", "E"]:
                if matrix_name in initial_params:
                    # Check if matrix is present in script (as variable or in data structure)
                    if (
                        matrix_name not in script_content
                        and f'"{matrix_name}"' not in script_content
                    ):
                        warnings.append(
                            f"Matrix {matrix_name} may not be properly injected into script"
                        )

            return {"valid": len(warnings) == 0, "warnings": warnings}
        except Exception as e:
            return {"valid": False, "warnings": [f"Failed to validate script: {e}"]}
