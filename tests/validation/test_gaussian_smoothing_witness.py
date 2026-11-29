"""Independent Kalman and Rauch–Tung–Striebel checks for fixed observations."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from gnn.cli import main
from gnn.validation.semantic_witness import (
    build_semantic_witness,
    verify_semantic_witness,
)
from gnn.validation.witness_source import condition_joint_gaussian, read_source
from tests.helpers.numerical_witness import read_source as independent_source
from tests.render.test_source_numerical_witnesses import authored_source

OBSERVATIONS = [[0.1, -0.2], [0.4, 0.2], [-0.1, 0.5], [0.3, 0.7]]


def fixed_source(observations):
    original = authored_source("gaussian")
    prefix, _, declaration = original.partition(b"## NumericalWitness\n")
    header = json.loads(declaration)
    header.update(
        schema="gnn-fixed-observation-gaussian-smoothing-v1",
        question="smoothing",
        observations=observations,
    )
    model = prefix.replace(
        b"num_timesteps: 4\nrandom_seed: 19",
        f"num_timesteps: {len(observations)}".encode(),
    )
    return model + b"## NumericalWitness\n" + json.dumps(header).encode() + b"\n"


def recursive_reference(parameters, observations):
    """Use forward Joseph updates and an independent RTS backward recursion."""
    f, h, q, r, mean, covariance = (
        np.asarray(parameters[name], dtype=np.float64)
        for name in ("F", "H", "Q", "R", "prior_mean", "prior_cov")
    )
    predictions, updated = [], []
    for index, observation in enumerate(observations):
        if index:
            mean = f @ mean
            covariance = f @ covariance @ f.T + q
        predictions.append((mean, covariance))
        gain = np.linalg.solve(h @ covariance @ h.T + r, h @ covariance).T
        mean = mean + gain @ (observation - h @ mean)
        residual = np.eye(len(mean)) - gain @ h
        covariance = residual @ covariance @ residual.T + gain @ r @ gain.T
        updated.append((mean, covariance))

    smoothed = updated.copy()
    for index in range(len(observations) - 2, -1, -1):
        mean, covariance = updated[index]
        predicted_mean, predicted_covariance = predictions[index + 1]
        future_mean, future_covariance = smoothed[index + 1]
        gain = np.linalg.solve(predicted_covariance, f @ covariance).T
        smoothed[index] = (
            mean + gain @ (future_mean - predicted_mean),
            covariance + gain @ (future_covariance - predicted_covariance) @ gain.T,
        )
    return smoothed, updated


def reported(observations):
    source = fixed_source(observations)
    original = independent_source(authored_source("gaussian"))
    smoothed, filtered = recursive_reference(
        original["parameters"], np.asarray(observations, dtype=np.float64)
    )
    means, covariances = zip(*smoothed, strict=True)
    payload = {
        "framework": "rxinfer",
        "dtype": "float64",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "state_ids": original["state_ids"],
        "observation_ids": original["observation_ids"],
        "initial_time": original["initial_time"],
        "axes": original["axes"],
        "question": "smoothing",
        "conditioning_horizon": [len(observations)] * len(observations),
        "num_timesteps": len(observations),
        "num_states": 3,
        "num_observations": 2,
        "inference_contract": "gnn_lgssm_fixed_observation_smoother_v1",
        "inference_mode": "gaussian_smoothing",
        "control_mode": "passive",
        "controls": np.zeros((len(observations), 3)).tolist(),
        "parameters": original["parameters"],
        "observations_continuous": observations,
        "beliefs": np.asarray(means).tolist(),
        "posterior_cov": np.asarray(covariances).tolist(),
    }
    return source, payload, filtered


@pytest.mark.parametrize("observations", [OBSERVATIONS, OBSERVATIONS[:1]])
def test_full_gaussian_conditioning_matches_independent_rts_and_replays(observations):
    source, payload, _ = reported(observations)
    witness = build_semantic_witness(source, json.dumps(payload).encode())
    assert witness["schema"] == "gnn-semantic-witness-v5"
    assert witness["status"] == "passed" and verify_semantic_witness(witness) == []
    assert witness["reference"]["conditioning_horizon"] == [len(observations)] * len(
        observations
    )
    assert witness["execution_evidence"]["execution_source_verified"] is False
    assert witness["formal_evidence"]["status"] == "unavailable"
    assert witness["comparisons"]["posterior_cov"]["max_abs_error"] < 1e-12


def test_late_authored_observation_changes_earlier_smoothed_beliefs():
    source, _, filtered = reported(OBSERVATIONS)
    changed = [*OBSERVATIONS[:-1], [2.0, -3.0]]
    perturbed, _, perturbed_filtered = reported(changed)
    first, covariance = condition_joint_gaussian(read_source(source), OBSERVATIONS)
    second, perturbed_covariance = condition_joint_gaussian(
        read_source(perturbed), changed
    )
    assert np.max(np.abs(first[:-1] - second[:-1])) > 0.1
    np.testing.assert_array_equal(covariance, perturbed_covariance)
    np.testing.assert_array_equal(filtered[0][0], perturbed_filtered[0][0])
    with pytest.raises(ValueError, match="exact authored observations"):
        condition_joint_gaussian(read_source(source), changed)


def test_filtering_values_cannot_substitute_for_gaussian_smoothing():
    source, payload, filtered = reported(OBSERVATIONS)
    means, covariances = zip(*filtered, strict=True)
    payload["beliefs"] = np.asarray(means).tolist()
    payload["posterior_cov"] = np.asarray(covariances).tolist()
    witness = build_semantic_witness(source, json.dumps(payload).encode())
    assert witness["comparisons"]["identity:inference_mode"]["status"] == "passed"
    assert witness["comparisons"]["beliefs"]["status"] == "failed"
    assert witness["comparisons"]["posterior_cov"]["status"] == "failed"
    assert verify_semantic_witness(witness) == []


@pytest.mark.parametrize(
    ("field", "value", "row", "status"),
    [
        (
            "observations_continuous",
            OBSERVATIONS[::-1],
            "observations_continuous",
            "failed",
        ),
        (
            "conditioning_horizon",
            [1, 2, 3, 4],
            "identity:conditioning_horizon",
            "refused",
        ),
        (
            "state_ids",
            ["velocity", "position", "bias"],
            "identity:state_ids",
            "refused",
        ),
        ("source_sha256", "0" * 64, "identity:source_sha256", "refused"),
        ("posterior_cov", [[[1.0]]], "posterior_cov", "refused"),
    ],
)
def test_gaussian_smoothing_reports_incompatible_evidence(field, value, row, status):
    source, payload, _ = reported(OBSERVATIONS)
    payload[field] = value
    witness = build_semantic_witness(source, json.dumps(payload).encode())
    assert witness["status"] in {"refused", "failed"}
    assert witness["comparisons"][row]["status"] == status
    assert verify_semantic_witness(witness) == []


def test_witness_cli_writes_and_checks_v5_receipt(tmp_path):
    source, payload, _ = reported(OBSERVATIONS)
    source_path = tmp_path / "model.md"
    result_path = tmp_path / "result.json"
    out = tmp_path / "witness.json"
    source_path.write_bytes(source)
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    assert (
        main(
            [
                "witness",
                str(source_path),
                "--results",
                str(result_path),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert main(["witness", "--verify", str(out)]) == 0
    assert json.loads(out.read_bytes())["schema"] == "gnn-semantic-witness-v5"
