"""Independent finite-state controls for the manuscript's visual atlas."""

from __future__ import annotations

from fractions import Fraction
from math import fsum, log
from pathlib import Path

import numpy as np
import pytest

from gnn.manuscript.atlas import SOURCE, BinaryChannel, entropy

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def model() -> BinaryChannel:
    return BinaryChannel.read(ROOT / SOURCE)


def test_source_orientation_and_rational_posteriors(model: BinaryChannel) -> None:
    assert model.likelihood == ((0.9, 0.2), (0.1, 0.8))
    assert model.prior == (0.5, 0.5)
    for state in (0, 1):
        assert model.transitions[state][state] == (0.95, 0.05)
        assert model.transitions[1 - state][state] == (0.05, 0.95)
    for o, expected in enumerate(((9, 2), (1, 8))):
        assert model.joint(o) == pytest.approx([Fraction(n, 20) for n in expected])
        assert model.evidence(o) == pytest.approx(Fraction(sum(expected), 20))
        assert model.posterior(o) == pytest.approx(
            [Fraction(n, sum(expected)) for n in expected]
        )


@pytest.mark.parametrize("o", [0, 1])
def test_gap_vanishes_at_exact_posterior(model: BinaryChannel, o: int) -> None:
    p = model.posterior(o)
    minimum = -log(model.evidence(o))
    assert model.free_energy(p[0], o) == pytest.approx(minimum)
    for x in (0, 0.1, 0.5, 0.9, 1):
        distance = fsum(v * log(v / p[s]) for s, v in enumerate((x, 1 - x)) if v)
        assert distance > 0
        assert model.free_energy(x, o) == pytest.approx(minimum + distance)


def test_channel_information_equals_expected_update(model: BinaryChannel) -> None:
    d = model.prior[0]
    expected = fsum(model.evidence(o) * model.gain(o) for o in (0, 1))
    assert model.information(d) == pytest.approx(expected)
    assert expected == pytest.approx(0.2753961152487704)
    for i in range(101):
        x = i / 100
        assert -1e-12 <= model.information(x) <= entropy(x) + 1e-12
    assert model.information(0) == model.information(1) == 0


@pytest.mark.parametrize("x", [float("nan"), float("inf"), -0.01, 1.01])
def test_domain_checks(model: BinaryChannel, x: float) -> None:
    for function in (entropy, model.information, lambda x: model.free_energy(x, 0)):
        with pytest.raises(ValueError):
            function(x)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("(0.9, 0.2)", "(0.9, 0.1)"),
        ("(0.5, 0.5)", "(0.6, 0.5)"),
        ("(0.95, 0.05)", "(0.95, 0.03)"),
        ("A[2,2,type=float]", "A[2,3,type=float]"),
        ("(0.5, 0.5)", "(1, 0)"),
    ],
)
def test_reject_out_of_contract_model(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "model.md"
    text = (ROOT / SOURCE).read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        BinaryChannel.read(path)


def test_transition_index_uses_final_axis_for_actions(tmp_path: Path) -> None:
    path = tmp_path / "model.md"
    text = (ROOT / SOURCE).read_text(encoding="utf-8")
    text = text.replace("(0.95, 0.05), (0.05, 0.95)", "(0.89, 0.31), (0.07, 0.78)")
    text = text.replace("(0.05, 0.95), (0.95, 0.05)", "(0.11, 0.69), (0.93, 0.22)")
    path.write_text(text, encoding="utf-8")
    changed = BinaryChannel.read(path)
    assert changed.transitions[1][0][1] == 0.69
    assert changed.transitions[0][1][1] == 0.78


def test_embedded_image_equivalence_detects_recolouring_and_transparency(
    tmp_path: Path,
) -> None:
    from PIL import Image

    from scripts.check_manuscript_atlas import _same_pixels

    source = tmp_path / "source.png"
    result = tmp_path / "embedded.png"
    rgba = Image.new("RGBA", (8, 5), (1, 2, 3, 255))
    rgba.save(source)
    rgb = rgba.convert("RGB")
    rgb.save(result)
    assert _same_pixels(source, result)
    rgba.putpixel((0, 0), (1, 2, 3, 254))
    rgba.save(source)
    assert not _same_pixels(source, result)
    rgb.save(source)
    rgb.putpixel((2, 3), (4, 5, 6))
    rgb.save(result)
    assert not _same_pixels(source, result)


def test_curve_grids_accept_real_scalars_and_reject_booleans(
    model: BinaryChannel,
) -> None:
    for x in np.linspace(0, 1, 7):
        assert model.information(x) == pytest.approx(model.information(float(x)))
        assert model.free_energy(x, 0) == pytest.approx(model.free_energy(float(x), 0))
    with pytest.raises(ValueError):
        model.information(False)
