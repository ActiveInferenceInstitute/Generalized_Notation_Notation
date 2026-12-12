#!/usr/bin/env python3
"""Canonical-spec mixins for the POMDP render processor."""

import itertools
import logging
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import numpy as np

from gnn.extract.pomdp_axes import b_shape_orders, stochastic_b_orders
from gnn.render.pomdp_contract import build_canonical_pomdp_spec, canonicalise_b_matrix
from gnn.render.pomdp_math import (
    _factor_action_counts,
    _is_kronecker_factorized_spec,
    _mixed_radix_digit,
    _normalise_columns,
    _normalise_prob_vector,
)

from ._support import _POMDPProcessorSupportMixin

if TYPE_CHECKING:
    from gnn.extract.pomdp_extractor import POMDPStateSpace

logger = logging.getLogger(__name__)

#: Relation tokens of a ``## Connections`` line, longest first.
_CONNECTION_RELATION = re.compile(r"\s*(->|>|-|\|)\s*")
_CONNECTION_NAME = re.compile(r"[A-Za-z_\u03c0][A-Za-z0-9_\u03c0]*")


def _connection_index(
    connections: Any,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Index neighbours and directed parents in their written order.

    Connections are ``(source, relation, target)`` triples or equivalent
    rendered-spec records. Each adjacent pair of groups in a chain, such as
    ``(s_f0) -> (A_m0) -> (o_m0)``, connects every name in one group with
    every name in the other.
    """
    neighbours: dict[str, list[str]] = {}
    parents: dict[str, list[str]] = {}
    for connection in connections or []:
        if isinstance(connection, dict):
            source = connection.get("source")
            relation = connection.get("relation")
            target = connection.get("target")
        elif isinstance(connection, (list, tuple)) and len(connection) >= 3:
            source, relation, target = connection[:3]
        else:
            continue
        if source is None or target is None:
            continue
        segments = _CONNECTION_RELATION.split(str(target))
        groups = [str(source), *segments[::2]]
        relations = [relation, *segments[1::2]]
        names = [_CONNECTION_NAME.findall(group) for group in groups]
        for left, edge, right in zip(names, relations, names[1:]):
            for side, others in ((left, right), (right, left)):
                for name in side:
                    bucket = neighbours.setdefault(name, [])
                    bucket.extend(other for other in others if other not in bucket)
            if edge in (">", "->"):
                for name in right:
                    bucket = parents.setdefault(name, [])
                    bucket.extend(other for other in left if other not in bucket)
    return neighbours, parents


def _descriptor_size(descriptor: Dict[str, Any]) -> int:
    return int(descriptor.get("size") or -1)


def _key_suffix(matrix_key: str) -> str:
    return (
        matrix_key.split("_", 1)[1].lower() if "_" in matrix_key else matrix_key.lower()
    )


def _descriptor_aliases(descriptor: Dict[str, Any]) -> set[str]:
    """A descriptor's full name and, for ``o_qc``/``s_f0``, the part after the role prefix."""
    name = str(descriptor.get("name", "")).lower()
    return {name, name.split("_", 1)[1]} if "_" in name else {name}


class _CanonicalSpecMixin(_POMDPProcessorSupportMixin):
    def _build_canonical_initialparameterization(
        self,
        pomdp_space: "POMDPStateSpace",
    ) -> tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Build the strict canonical A/B/C/D/E contract used by renderers."""
        matrices = getattr(pomdp_space, "matrices", None) or {}
        provenance = dict(getattr(pomdp_space, "matrix_provenance", None) or {})
        has_canonical = all(key in matrices for key in ("A", "B", "C", "D"))

        if has_canonical:
            initial = {key: matrices[key] for key in ("A", "B", "C", "D")}
            if "E" in matrices:
                initial["E"] = matrices["E"]
            gnn_spec = {
                "initialparameterization": initial,
                "model_parameters": getattr(pomdp_space, "model_parameters", None)
                or {},
                "num_states": pomdp_space.num_states,
                "num_observations": pomdp_space.num_observations,
                "num_actions": pomdp_space.num_actions,
                "matrix_provenance": provenance,
            }
            canonical = build_canonical_pomdp_spec(gnn_spec)
            return (
                canonical["initialparameterization"],
                canonical["matrix_provenance"],
                canonical["model_parameters"],
            )

        time_indexed_b = self._time_indexed_transition_key(matrices)
        if time_indexed_b and all(key in matrices for key in ("A", "C", "D")):
            b_tensor = self._canonicalise_time_indexed_B(
                matrices[time_indexed_b],
                max(1, int(getattr(pomdp_space, "num_actions", 1))),
            )
            initial = {
                "A": matrices["A"],
                "B": b_tensor.tolist(),
                "C": matrices["C"],
                "D": matrices["D"],
            }
            if "E" in matrices:
                initial["E"] = matrices["E"]
            provenance["B"] = {
                "source": "time_indexed_transition_projection",
                "source_key": time_indexed_b,
                "shape": list(b_tensor.shape),
                "derived": True,
                "reason": "PyMDP static transition contract uses the declared B_t tensor for execution",
            }
            gnn_spec = {
                "initialparameterization": initial,
                "model_parameters": getattr(pomdp_space, "model_parameters", None)
                or {},
                "num_states": pomdp_space.num_states,
                "num_observations": pomdp_space.num_observations,
                "num_actions": pomdp_space.num_actions,
                "matrix_provenance": provenance,
            }
            canonical = build_canonical_pomdp_spec(gnn_spec)
            return (
                canonical["initialparameterization"],
                canonical["matrix_provenance"],
                canonical["model_parameters"],
            )

        if any(str(key).startswith("E_agent") for key in matrices):
            raise ValueError(
                "Agent-specific habit priors E_agentN require a supported composition; declared values cannot be omitted"
            )
        joint, joint_provenance = self._compose_factored_pomdp(pomdp_space)
        initial = {
            "A": joint["A"],
            "B": joint["B"],
            "C": joint["C"],
            "D": joint["D"],
        }
        if "E" in matrices:
            initial["E"] = matrices["E"]
        provenance.update(joint_provenance)
        joint_num_actions = int(
            joint.get("num_actions") or pomdp_space.num_actions or 1
        )
        canonical_model_parameters = {
            **(getattr(pomdp_space, "model_parameters", None) or {}),
            "num_hidden_states": len(initial["D"]),
            "num_obs": len(initial["A"]),
            "num_actions": joint_num_actions,
        }
        # Composition has already produced canonical axes. The original
        # per-factor/source declaration must never re-transpose this derived
        # joint tensor, including equal-sized state/action dimensions.
        canonical_model_parameters["b_tensor_order"] = (
            "next_state_previous_state_action"
        )
        gnn_spec = {
            "initialparameterization": initial,
            "model_parameters": canonical_model_parameters,
            "num_states": len(initial["D"]),
            "num_observations": len(initial["A"]),
            "num_actions": joint_num_actions,
            "matrix_provenance": provenance,
        }
        canonical = build_canonical_pomdp_spec(gnn_spec)
        return (
            canonical["initialparameterization"],
            canonical["matrix_provenance"],
            canonical["model_parameters"],
        )

    def _compose_factored_pomdp(
        self, pomdp_space: "POMDPStateSpace"
    ) -> tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Compose factored POMDP matrices into a joint PyMDP model without dropping factors.

        Each ``A_*``/``C_*`` matrix binds to one observation modality and each
        ``B_*``/``D_*`` matrix to one state factor through
        :meth:`_match_descriptor_index`; an ``A_*`` matrix binds its state axes
        through :meth:`_match_state_indices_for_matrix`. Next-state and
        next-observation aliases (``role == "bookkeeping"``, such as
        ``o_prime``) are not factors of the joint space.
        """
        matrices = getattr(pomdp_space, "matrices", None) or {}
        state_factors = [
            factor
            for factor in (getattr(pomdp_space, "state_factors", None) or [])
            if factor.get("size") and factor.get("role") != "bookkeeping"
        ]
        obs_modalities = [
            modality
            for modality in (getattr(pomdp_space, "observation_modalities", None) or [])
            if modality.get("size") and modality.get("role") != "bookkeeping"
        ]
        neighbours, parents = _connection_index(
            getattr(pomdp_space, "connections", None)
        )
        likelihood_modalities: Dict[str, int] = {}
        transition_factors: Dict[str, int] = {}

        if not state_factors:
            raise ValueError("Factored POMDP is missing state factor metadata")
        if not obs_modalities:
            raise ValueError("Factored POMDP is missing observation modality metadata")

        observation_names = {
            str(modality["name"]) for modality in obs_modalities if modality.get("name")
        }
        for matrix_key in matrices:
            if not matrix_key.startswith(("A_", "B_")):
                continue
            observed_parents = observation_names.intersection(
                parents.get(matrix_key, ())
            )
            if observed_parents:
                raise ValueError(
                    "unsupported-composition: flat factored rendering cannot preserve "
                    f"observed parents {', '.join(sorted(observed_parents))} of {matrix_key}; "
                    "declare a supported structure-preserving execution_contract"
                )

        state_sizes = [int(factor["size"]) for factor in state_factors]
        obs_sizes = [int(modality["size"]) for modality in obs_modalities]
        state_tuples = list(itertools.product(*[range(size) for size in state_sizes]))
        obs_tuples = list(itertools.product(*[range(size) for size in obs_sizes]))
        num_states = len(state_tuples)
        num_obs = len(obs_tuples)
        # Per-factor coordinate columns of every flat joint index, in the same
        # C order as ``state_tuples``/``obs_tuples``. The joint tensors below
        # are filled with numpy fancy indexing instead of per-element Python
        # loops (core-038); each element gets the same float64 products in the
        # same key order, so results are bit-identical.
        state_coords = np.array(state_tuples, dtype=np.intp).reshape(
            num_states, len(state_sizes)
        )
        obs_coords = np.array(obs_tuples, dtype=np.intp).reshape(
            num_obs, len(obs_sizes)
        )

        a_keys = sorted(key for key in matrices if key.startswith("A_"))
        b_keys = sorted(key for key in matrices if key.startswith("B_"))
        c_keys = sorted(key for key in matrices if key.startswith("C_"))
        d_keys = sorted(key for key in matrices if key.startswith("D_"))

        # MAJ-02: Kronecker-factorized specs carry independent per-factor
        # action spaces; the joint action space is their product. Shared-
        # control factored specs (gridworld) and multi-agent specs keep the
        # extractor's flat ``num_actions`` (one joint action index applied to
        # every factor).
        kronecker_factorized = _is_kronecker_factorized_spec(pomdp_space)
        factor_action_counts = _factor_action_counts(matrices, b_keys)
        if kronecker_factorized and factor_action_counts:
            num_actions = max(1, int(np.prod(factor_action_counts)))
        else:
            num_actions = max(1, int(getattr(pomdp_space, "num_actions", 1)))
            if any(key.startswith("B_agent") for key in b_keys):
                active_action_counts = {
                    count for count in factor_action_counts if count > 1
                }
                if len(active_action_counts) > 1 or (
                    active_action_counts and num_actions not in active_action_counts
                ):
                    raise ValueError(
                        "unsupported-agent-action-composition: per-agent action dimensions "
                        f"{factor_action_counts} cannot use the declared shared action count "
                        f"{num_actions}"
                    )

        if not kronecker_factorized and any(
            count not in (1, num_actions) for count in factor_action_counts
        ):
            raise ValueError(
                "unsupported-action-composition: independently timed action counts "
                f"{factor_action_counts} cannot be flattened into {num_actions} shared actions; "
                "declare a supported structure-preserving execution_contract"
            )

        if not a_keys:
            raise ValueError("Factored POMDP is missing A_* likelihood matrices")
        if not b_keys:
            raise ValueError("Factored POMDP is missing B_* transition matrices")
        if not d_keys:
            raise ValueError("Factored POMDP is missing D_* prior vectors")

        A_joint = np.ones((num_obs, num_states), dtype=np.float64)
        for key in a_keys:
            matrix = np.asarray(matrices[key], dtype=np.float64)
            if matrix.ndim not in (2, 3):
                raise ValueError(
                    f"{key} must be 2D or 3D for PyMDP composition, got shape {matrix.shape}"
                )
            source_shape: tuple[int, ...] = matrix.shape
            matrix = _normalise_columns(matrix.reshape(source_shape[0], -1)).reshape(
                source_shape
            )
            obs_index = self._match_descriptor_index(
                key, obs_modalities, source_shape[0], linked=neighbours.get(key, ())
            )
            likelihood_modalities[_key_suffix(key)] = obs_index
            state_indices = self._match_state_indices_for_matrix(
                key, state_factors, source_shape[1:], linked=neighbours.get(key, ())
            )
            matrix_index: list[Any] = [obs_coords[:, obs_index][:, None]]
            matrix_index.extend(
                state_coords[:, index][None, :] for index in state_indices
            )
            A_joint *= matrix[tuple(matrix_index)]
        A_joint = _normalise_columns(A_joint, allow_weights=True)

        B_joint = np.ones((num_states, num_states, num_actions), dtype=np.float64)
        component_b_provenance: dict[str, Any] = {}
        for key, factor_actions in zip(b_keys, factor_action_counts):
            factor_index = self._match_descriptor_index(
                key, state_factors, linked=neighbours.get(key, ())
            )
            if factor_index in transition_factors.values():
                raise ValueError(
                    f"Duplicate transition binding for {state_factors[factor_index]['name']}: {key}"
                )
            transition_factors[_key_suffix(key)] = factor_index
            factor_size = state_sizes[factor_index]
            tensor, transition_provenance = (
                self._canonicalise_factored_B_with_provenance(
                    matrices[key],
                    factor_size,
                    factor_actions,
                    agent_matrix=key.startswith("B_agent"),
                    matrix_name=key,
                    model_parameters={
                        **(getattr(pomdp_space, "model_parameters", None) or {}),
                        **(
                            {
                                "b_tensor_order": (
                                    getattr(pomdp_space, "model_parameters", None) or {}
                                )[f"b_tensor_order_{key[2:]}"]
                            }
                            if f"b_tensor_order_{key[2:]}"
                            in (getattr(pomdp_space, "model_parameters", None) or {})
                            else {}
                        ),
                    },
                )
            )
            # The structured matrices remain original source values. The
            # derived joint B has its own canonical order and must never
            # overwrite the retained component tensor's source orientation.
            component_b_provenance[key] = {
                **(
                    (getattr(pomdp_space, "matrix_provenance", None) or {}).get(key)
                    or {}
                ),
                "source_order": transition_provenance["source_order"],
                "source_shape": list(np.asarray(matrices[key]).shape),
                "declared_order_explicit": transition_provenance[
                    "declared_order_explicit"
                ],
                "canonicalization": transition_provenance,
            }
            for action in range(num_actions):
                if kronecker_factorized:
                    source_action = _mixed_radix_digit(
                        action, factor_action_counts, factor_index
                    )
                else:
                    source_action = action if tensor.shape[2] > 1 else 0
                factor_coords = state_coords[:, factor_index]
                B_joint[:, :, action] *= np.asarray(tensor, dtype=np.float64)[
                    factor_coords[:, None], factor_coords[None, :], source_action
                ]
        for action in range(num_actions):
            B_joint[:, :, action] = _normalise_columns(
                B_joint[:, :, action], allow_weights=True
            )

        if c_keys:
            C_joint = np.zeros(num_obs, dtype=np.float64)
            for key in c_keys:
                vector = np.asarray(matrices[key], dtype=np.float64).flatten()
                obs_index = self._match_descriptor_index(
                    key,
                    obs_modalities,
                    vector.shape[0],
                    linked=neighbours.get(key, ()),
                    sibling=likelihood_modalities.get(_key_suffix(key)),
                )
                C_joint += vector[obs_coords[:, obs_index]]
        elif getattr(pomdp_space, "passive_model", False):
            C_joint = np.zeros(num_obs, dtype=np.float64)
        else:
            raise ValueError("Factored POMDP is missing C_* preference vectors")

        D_joint = np.ones(num_states, dtype=np.float64)
        for key in d_keys:
            vector = _normalise_prob_vector(np.asarray(matrices[key], dtype=np.float64))
            factor_index = self._match_descriptor_index(
                key,
                state_factors,
                vector.shape[0],
                linked=neighbours.get(key, ()),
                sibling=transition_factors.get(_key_suffix(key)),
            )
            D_joint *= vector[state_coords[:, factor_index]]
        D_joint = _normalise_prob_vector(D_joint, allow_weights=True)

        provenance: dict[str, Any] = {
            **component_b_provenance,
            "A": {
                "source": "factored_joint_composition",
                "normalization_scope": "derived_product_of_validated_source_conditionals",
                "source_keys": a_keys,
                "shape": list(A_joint.shape),
                "derived": True,
            },
            "B": {
                "source": "factored_joint_composition",
                "normalization_scope": "derived_product_of_validated_source_conditionals",
                "source_keys": b_keys,
                "shape": list(B_joint.shape),
                "derived": True,
                "factor_action_counts": factor_action_counts,
                "kronecker_factorized": kronecker_factorized,
            },
            "C": {
                "source": "factored_joint_composition",
                "normalization_scope": "derived_product_of_validated_source_conditionals",
                "source_keys": c_keys,
                "shape": list(C_joint.shape),
                "derived": True,
            },
            "D": {
                "source": "factored_joint_composition",
                "normalization_scope": "derived_product_of_validated_source_conditionals",
                "source_keys": d_keys,
                "shape": list(D_joint.shape),
                "derived": True,
            },
        }

        return (
            {
                "A": A_joint.tolist(),
                "B": B_joint.tolist(),
                "C": C_joint.tolist(),
                "D": D_joint.tolist(),
                "num_actions": num_actions,
                "kronecker_factorized": kronecker_factorized,
            },
            provenance,
        )

    def _canonicalise_time_indexed_B(self, value: Any, num_actions: int) -> np.ndarray:
        """Canonicalize B_t to (next_state, previous_state, action)."""
        raw = np.asarray(value, dtype=np.float64)
        if raw.ndim == 2:
            tensor = raw[:, :, np.newaxis]
        elif raw.ndim == 3:
            if raw.shape[0] == num_actions and raw.shape[1] == raw.shape[2]:
                tensor = raw.transpose(1, 2, 0)
            elif raw.shape[0] == raw.shape[1] and raw.shape[2] in {1, num_actions}:
                tensor = raw
            else:
                raise ValueError(
                    f"B_t must be action-first or canonical 3D tensor, got shape {raw.shape}"
                )
        else:
            raise ValueError(f"B_t must be 2D or 3D, got shape {raw.shape}")
        for action in range(tensor.shape[2]):
            tensor[:, :, action] = _normalise_columns(tensor[:, :, action])
        return tensor

    def _canonicalise_factored_B(
        self,
        value: Any,
        factor_size: int,
        num_actions: int,
        *,
        agent_matrix: bool = False,
        model_parameters: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Apply the shared declared-axis and source-probability boundary."""
        return self._canonicalise_factored_B_with_provenance(
            value,
            factor_size,
            num_actions,
            agent_matrix=agent_matrix,
            model_parameters=model_parameters,
        )[0]

    def _canonicalise_factored_B_with_provenance(
        self,
        value: Any,
        factor_size: int,
        num_actions: int,
        *,
        agent_matrix: bool = False,
        matrix_name: str = "B",
        model_parameters: Optional[Dict[str, Any]] = None,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        """Bind retained source axes to the same strict joint canonicalization."""
        parameters = dict(model_parameters or {})
        raw = np.asarray(value)
        declared_order = any(
            parameters.get(k)
            for k in ("b_tensor_order", "B_tensor_order", "transition_tensor_order")
        )
        orientation_resolution = (
            "declared_model_parameter" if declared_order else "shape_inferred"
        )
        if (
            agent_matrix
            and not declared_order
            and raw.ndim == 3
            and raw.shape[0] in {1, num_actions}
            and raw.shape[1:] == (factor_size, factor_size)
        ):
            parameters["b_tensor_order"] = "action_next_state_previous_state"
            orientation_resolution = "native_agent_action_first_default"
        canonical, provenance = canonicalise_b_matrix(
            value,
            num_states=factor_size,
            num_actions=num_actions,
            model_parameters=parameters,
        )
        if not declared_order and raw.ndim == 3:
            possible = stochastic_b_orders(
                raw,
                raw.shape,
                b_shape_orders(raw.shape, states=factor_size, actions=num_actions),
            )
            if len(possible) > 1:
                logger.warning(
                    "%s has multiple stochastic axis orders %s. Using %s. "
                    "Declare b_tensor_order%s to bind the stored layout.",
                    matrix_name,
                    ", ".join(possible),
                    provenance["source_order"],
                    matrix_name[1:],
                )
        return np.asarray(canonical), {
            **provenance,
            "orientation_resolution": orientation_resolution,
            "declared_order_explicit": bool(declared_order),
        }

    def _match_descriptor_index(
        self,
        matrix_key: str,
        descriptors: List[Dict[str, Any]],
        required_size: Optional[int] = None,
        *,
        linked: Sequence[str] = (),
        sibling: Optional[int] = None,
    ) -> int:
        """Bind a per-modality or per-factor matrix to one descriptor.

        Candidates of the wrong size (when ``required_size`` is given) are
        ignored throughout. The first rule that selects exactly one
        descriptor decides:

        1. the descriptors ``matrix_key`` is connected to in ``## Connections``
           (``A_qc>o_quality``);
        2. the descriptor the key suffix names exactly (``A_qc`` and
           ``o_qc``; ``D_f1`` and ``s_f1``);
        3. ``sibling``, the descriptor already bound to the matrix sharing
           the suffix (``C_qc`` follows ``A_qc``, ``D_f1`` follows ``B_f1``);
        4. a descriptor whose name contains the suffix, then the only
           descriptor of the required size, then the only descriptor.

        Anything else is ambiguous and raises ``ValueError``.
        """

        def sized(indices: Sequence[int]) -> List[int]:
            unique = list(dict.fromkeys(indices))
            if required_size is None:
                return unique
            return [
                index
                for index in unique
                if _descriptor_size(descriptors[index]) == int(required_size)
            ]

        positions = {
            str(descriptor.get("name", "")): index
            for index, descriptor in enumerate(descriptors)
        }
        connected = sized([positions[name] for name in linked if name in positions])
        if len(connected) == 1:
            return connected[0]
        suffix = _key_suffix(matrix_key)
        exact = sized(
            [
                index
                for index, descriptor in enumerate(descriptors)
                if suffix in _descriptor_aliases(descriptor)
            ]
        )
        if len(exact) == 1:
            return exact[0]
        if sibling is not None and sized([sibling]) == [sibling]:
            return sibling
        matches = [
            index
            for index, descriptor in enumerate(descriptors)
            if suffix in str(descriptor.get("name", "")).lower()
        ]
        if required_size is not None:
            matches = sized(matches) or sized(range(len(descriptors)))
        if len(matches) == 1:
            return matches[0]
        if not matches and len(descriptors) == 1:
            return 0
        raise ValueError(
            f"Could not map {matrix_key} to descriptors {[d.get('name') for d in descriptors]}; "
            f"connect {matrix_key} to exactly one of them in ## Connections "
            "or name it after one"
        )

    def _match_state_indices_for_matrix(
        self,
        matrix_key: str,
        state_factors: List[Dict[str, Any]],
        matrix_state_shape: tuple[int, ...],
        *,
        linked: Sequence[str] = (),
    ) -> List[int]:
        """Bind each state axis of a likelihood matrix to one state factor.

        When the state factors ``matrix_key`` is connected to have exactly the
        matrix's state-axis sizes, they bind those axes in the written
        connection order (``(s_f1, s_f0) > A`` binds axis 1 to ``s_f1``),
        else in the factors' declaration order. The written order wins even
        when equal factor sizes would make both fit, so the binding does not
        depend on whether the sizes happen to be equal. Otherwise a
        single axis binds through :meth:`_match_descriptor_index` and several
        axes bind, in order, to the first unused factor of each size.
        """
        positions = {
            str(factor.get("name", "")): index
            for index, factor in enumerate(state_factors)
        }
        parents = list(
            dict.fromkeys(positions[name] for name in linked if name in positions)
        )
        sizes = [int(size) for size in matrix_state_shape]
        for order in (parents, sorted(parents)):
            if order and [_descriptor_size(state_factors[i]) for i in order] == sizes:
                return order
        if len(matrix_state_shape) == 1:
            return [
                self._match_descriptor_index(
                    matrix_key, state_factors, matrix_state_shape[0], linked=linked
                )
            ]
        indices: List[int] = []
        used: set[int] = set()
        for size in matrix_state_shape:
            matches = [
                index
                for index, factor in enumerate(state_factors)
                if index not in used and int(factor.get("size") or -1) == int(size)
            ]
            if not matches:
                raise ValueError(
                    f"Could not map {matrix_key} state shape {matrix_state_shape} to state factors"
                )
            index = matches[0]
            used.add(index)
            indices.append(index)
        return indices
