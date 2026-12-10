"""Factored models with several observation modalities render on every admitting frame.

``structured/factored_multimodality.md`` has two equal-sized state factors and
three equal-sized modalities named for what they observe (``o_qc``,
``o_gauge``, ``o_trip``). Shapes alone cannot bind ``A_qc`` to its parent
factor, so the shared factored composer used to fail with ``Could not map
A_qc to descriptors`` on every discrete renderer. The composer now binds each
matrix through the declared ``## Connections``, exact names and sibling
matrices before falling back to substring and size matching.

The corpus cell checks that every frame either renders the model or refuses
it with its typed reason and no output, that each rendered artifact satisfies
the frame's output contract, and that the composed joint model equals an
independent product of the authored conditionals.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gnn.extract.model_kinds import ModelKind
from gnn.extract.pomdp_extractor import extract_pomdp_from_file
from gnn.render.contracts import CONTRACTS, validate_rendered_output
from gnn.render.framework_registry import FRAMEWORK_REGISTRY
from gnn.render.pomdp_contract import detect_pomdp_space_model_kinds
from gnn.render.pomdp_processor import POMDPRenderProcessor, pomdp_to_gnn_spec

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "input"
    / "gnn_files"
    / "structured"
    / "factored_multimodality.md"
)

#: Frames whose gate admits the model and whose renderer composes it.
ADMITTING = (
    "pymdp",
    "activeinference_jl",
    "jax",
    "discopy",
    "pytorch",
    "numpyro",
    "stan",
    "thrml",
)

#: Frames that refuse the model, with the typed class each one reports.
REFUSING = {
    # RxInfer's native factored model is the fixed two-modality layout.
    "rxinfer": "unsupported-rxinfer:",
    "bnlearn": "unsupported-bnlearn:",
    "cpomdp": "unsupported-discrete-state:",
    "ngclearn": "unsupported-discrete-state:",
}


@pytest.fixture(scope="module")
def pomdp() -> object:
    space = extract_pomdp_from_file(SOURCE, strict_validation=True)
    assert space is not None
    return space


def test_every_frame_is_classified() -> None:
    assert set(ADMITTING).isdisjoint(REFUSING)
    assert set(ADMITTING) | set(REFUSING) == set(FRAMEWORK_REGISTRY)


def test_model_is_a_plain_factored_model(pomdp: object) -> None:
    assert detect_pomdp_space_model_kinds(pomdp) == frozenset({ModelKind.FACTORED})  # type: ignore[arg-type]
    factors = [factor["name"] for factor in pomdp.state_factors]  # type: ignore[attr-defined]
    modalities = [m["name"] for m in pomdp.observation_modalities]  # type: ignore[attr-defined]
    assert factors == ["s_f0", "s_f1"]
    assert modalities == ["o_qc", "o_gauge", "o_trip"]


@pytest.mark.parametrize("framework", ADMITTING)
def test_admitting_frames_render_a_conforming_artifact(
    pomdp: object, framework: str, tmp_path: Path
) -> None:
    processor = POMDPRenderProcessor(tmp_path)
    gate = processor._validate_pomdp_framework_compatibility(pomdp, framework)
    assert gate["compatible"] is True, gate
    result = processor._process_single_framework(pomdp, framework)
    assert result["success"] is True, result
    assert result.get("unsupported") is None, result
    extension = str(FRAMEWORK_REGISTRY[framework]["file_extension"])
    artifacts = [
        Path(path)
        for path in result.get("output_files") or []
        if Path(path).suffix == extension
    ]
    assert artifacts, result
    code = artifacts[0].read_text(encoding="utf-8")
    assert code.strip(), artifacts[0]
    if extension == ".py":
        compile(code, str(artifacts[0]), "exec")
    if framework in CONTRACTS:
        assert (
            validate_rendered_output(code, framework, file_path=artifacts[0].name) == []
        )


@pytest.mark.parametrize("framework", sorted(REFUSING))
def test_refusing_frames_report_their_typed_reason(
    pomdp: object, framework: str, tmp_path: Path
) -> None:
    result = POMDPRenderProcessor(tmp_path)._process_single_framework(pomdp, framework)
    assert result["status"] == "unsupported", result
    assert result["success"] is False, result
    assert result["unsupported"] is True, result
    assert REFUSING[framework] in result["message"], result
    assert "Could not map" not in result["message"], result
    assert result["output_files"] == [], result


def test_joint_model_is_the_product_of_the_authored_conditionals(
    pomdp: object,
) -> None:
    matrices = pomdp.matrices  # type: ignore[attr-defined]
    a_qc = np.asarray(matrices["A_qc"], dtype=float)  # [o_qc, s_f0]
    a_gauge = np.asarray(matrices["A_gauge"], dtype=float)  # [o_gauge, s_f0, s_f1]
    a_trip = np.asarray(matrices["A_trip"], dtype=float)  # [o_trip, s_f1]
    b_f0 = np.asarray(matrices["B_f0"], dtype=float)  # [next, previous]
    # Authored [action, previous, next]; canonical is [next, previous, action].
    b_f1 = np.asarray(matrices["B_f1"], dtype=float).transpose(2, 1, 0)

    expected_a = np.einsum("xi,yij,zj->xyzij", a_qc, a_gauge, a_trip).reshape(8, 4)
    expected_b = np.einsum("ik,jla->ijkla", b_f0, b_f1).reshape(4, 4, 2)
    c = [
        np.asarray(matrices[key], dtype=float) for key in ("C_qc", "C_gauge", "C_trip")
    ]
    expected_c = (
        c[0][:, None, None] + c[1][None, :, None] + c[2][None, None, :]
    ).ravel()
    expected_d = np.kron(
        np.asarray(matrices["D_f0"], dtype=float),
        np.asarray(matrices["D_f1"], dtype=float),
    )

    initial = pomdp_to_gnn_spec(pomdp)["initialparameterization"]  # type: ignore[arg-type]
    np.testing.assert_allclose(np.asarray(initial["A"]), expected_a, atol=1e-12)
    np.testing.assert_allclose(np.asarray(initial["B"]), expected_b, atol=1e-12)
    np.testing.assert_allclose(np.asarray(initial["C"]), expected_c, atol=1e-12)
    np.testing.assert_allclose(np.asarray(initial["D"]), expected_d, atol=1e-12)


def _descriptors(*named: tuple[str, int]) -> list[dict[str, object]]:
    return [{"name": name, "size": size, "role": "factor"} for name, size in named]


class TestDescriptorBinding:
    """The binding order of ``_match_descriptor_index``."""

    def test_exact_name_wins_over_a_substring(self, tmp_path: Path) -> None:
        modalities = _descriptors(("o_qc", 2), ("o_c", 2))
        processor = POMDPRenderProcessor(tmp_path)
        assert processor._match_descriptor_index("A_c", modalities, 2) == 1
        assert processor._match_descriptor_index("A_qc", modalities, 2) == 0

    def test_a_declared_connection_wins_over_names(self, tmp_path: Path) -> None:
        modalities = _descriptors(("o_quality", 2), ("o_cost", 2))
        processor = POMDPRenderProcessor(tmp_path)
        assert (
            processor._match_descriptor_index(
                "A_qc", modalities, 2, linked=["s_f0", "o_cost"]
            )
            == 1
        )

    def test_a_sibling_binds_a_preference_without_its_own_evidence(
        self, tmp_path: Path
    ) -> None:
        modalities = _descriptors(("o_quality", 2), ("o_cost", 2))
        processor = POMDPRenderProcessor(tmp_path)
        assert processor._match_descriptor_index("C_qc", modalities, 2, sibling=1) == 1

    def test_ambiguity_names_the_remedy(self, tmp_path: Path) -> None:
        factors = _descriptors(("s_f0", 2), ("s_f1", 2))
        with pytest.raises(ValueError, match=r"Could not map A_qc .*## Connections"):
            POMDPRenderProcessor(tmp_path)._match_descriptor_index("A_qc", factors, 2)

    def test_connected_parents_bind_state_axes_in_connection_order(
        self, tmp_path: Path
    ) -> None:
        factors = _descriptors(("s_f0", 2), ("s_f1", 3), ("s_f2", 2))
        processor = POMDPRenderProcessor(tmp_path)
        # Declaration order (s_f1, s_f2) matches the axis sizes.
        assert processor._match_state_indices_for_matrix(
            "A_x", factors, (3, 2), linked=["s_f2", "s_f1"]
        ) == [1, 2]
        # Only the written order (s_f2, s_f1) matches.
        assert processor._match_state_indices_for_matrix(
            "A_x", factors, (2, 3), linked=["s_f2", "s_f1"]
        ) == [2, 1]
        # Without connections a subset of equal-sized factors is ambiguous.
        assert processor._match_state_indices_for_matrix(
            "A_x", factors, (2,), linked=["s_f2"]
        ) == [2]
        with pytest.raises(ValueError, match="Could not map A_x"):
            processor._match_state_indices_for_matrix("A_x", factors, (2,))


def test_chained_connections_and_bookkeeping_aliases(tmp_path: Path) -> None:
    """``(s) -> (A) -> (o)`` chains bind, and ``o_prime`` is not a modality."""
    space = SimpleNamespace(
        matrices={
            "A_left": [[0.8, 0.3], [0.2, 0.7]],
            "A_right": [[0.6, 0.1], [0.4, 0.9]],
            "B_f0": [[0.9, 0.2], [0.1, 0.8]],
            "B_f1": [[0.7, 0.4], [0.3, 0.6]],
            "C_left": [0.0, 1.0],
            "C_right": [1.0, 0.0],
            "D_f0": [0.5, 0.5],
            "D_f1": [0.25, 0.75],
        },
        model_parameters={},
        state_factors=_descriptors(("s_f0", 2), ("s_f1", 2)),
        observation_modalities=[
            *_descriptors(("o_a", 2), ("o_b", 2)),
            {"name": "o_prime", "size": 2, "role": "bookkeeping"},
        ],
        connections=[
            ("(s_f1)", "->", "(A_left) -> (o_b)"),
            ("s_f0", ">", "A_right"),
            ("A_right", ">", "o_a"),
            ("C_left", "-", "o_b"),
            ("C_right", "-", "o_a"),
        ],
        num_actions=1,
        passive_model=True,
    )
    joint, _provenance = POMDPRenderProcessor(tmp_path)._compose_factored_pomdp(space)
    a_left = np.asarray(space.matrices["A_left"])  # [o_b, s_f1]
    a_right = np.asarray(space.matrices["A_right"])  # [o_a, s_f0]
    # Joint rows are (o_a, o_b); columns are (s_f0, s_f1).
    expected = np.einsum("ai,bj->abij", a_right, a_left).reshape(4, 4)
    np.testing.assert_allclose(np.asarray(joint["A"]), expected, atol=1e-12)
    expected_c = (
        np.asarray(space.matrices["C_right"])[:, None]
        + np.asarray(space.matrices["C_left"])[None, :]
    ).ravel()
    np.testing.assert_allclose(np.asarray(joint["C"]), expected_c, atol=1e-12)


@pytest.mark.parametrize(
    ("connection", "matrix_key"),
    [
        (("o_gauge", ">", "A_qc"), "A_qc"),
        ({"source": "o_gauge", "relation": "->", "target": "B_f0"}, "B_f0"),
        (("(s_f0)", "->", "(A_gauge) -> (o_gauge) -> (B_f0)"), "B_f0"),
    ],
)
def test_flat_composition_refuses_observed_parent(
    tmp_path: Path, pomdp: object, connection: object, matrix_key: str
) -> None:
    """An equal-width observed channel cannot stand in for a state or action."""
    from copy import deepcopy

    space = deepcopy(pomdp)
    space.connections.append(connection)  # type: ignore[attr-defined]
    # Both observed gauge and latent factors have cardinality 2 in this source.
    # This tensor is shape-compatible with an extra latent or control axis.
    matrix = np.asarray(space.matrices[matrix_key])  # type: ignore[attr-defined]
    space.matrices[matrix_key] = np.stack((matrix, matrix[::-1]), axis=-1)  # type: ignore[attr-defined]
    with pytest.raises(
        ValueError,
        match=rf"^unsupported-composition: .*observed parents o_gauge of {matrix_key};",
    ):
        POMDPRenderProcessor(tmp_path)._compose_factored_pomdp(space)  # type: ignore[arg-type]
