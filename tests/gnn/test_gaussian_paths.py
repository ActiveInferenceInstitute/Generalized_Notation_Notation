"""Check three Gaussian questions independently of the worked derivation."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import multivariate_normal


@pytest.fixture(scope="module")
def example():
    file = Path(__file__).resolve().parents[2] / "examples/gaussian_paths/compare.py"
    return SimpleNamespace(**runpy.run_path(str(file)))


@pytest.fixture
def coupled(example):
    law = example.Gaussian
    prior = law(np.array([-0.4, 0.3]), np.array([[1.5, 0.6], [0.6, 1.2]]))
    channel = example.Sensor(
        np.array([[1.0, -0.5], [0.6, 0.9]]), np.array([[1.3, -0.4], [-0.4, 0.7]])
    )
    preference = law(np.array([0.1, -0.7]), np.array([[0.65, 0.3], [0.3, 1.7]]))
    return prior, channel, preference


def test_nondiagonal_minimum_by_direct_search(coupled):
    prior, sensor, preference = coupled
    p, v = prior.cov, preference.cov
    assert np.linalg.norm(p @ v - v @ p) > 0.5
    h, r = sensor.h, sensor.noise
    k = np.linalg.solve(p, np.eye(2)) + h.T @ np.linalg.solve(v, h)
    geometry = h.T @ np.linalg.solve(r, h)
    assert np.linalg.norm(k @ geometry - geometry @ k) > 0.1

    # Fit all five parameters independently in Cholesky coordinates. SciPy
    # log densities at each law's mean supply the normalizers.
    def costs(loc, cov, target):
        ref = multivariate_normal(target.mean, target.cov)
        return (
            -ref.logpdf(loc)
            + 0.5 * np.trace(np.linalg.solve(target.cov, cov))
            - multivariate_normal(loc, cov).entropy()
        )

    def unpack(x):
        a, b, c = x[2:]
        factor = np.array([[np.exp(a), 0.0], [b, np.exp(c)]])
        return x[:2], factor @ factor.T

    def loss(x):
        u, s = unpack(x)
        return (
            costs(u, s, prior)
            + costs(h @ u, h @ s @ h.T + r, preference)
            + multivariate_normal(cov=r).entropy()
        )

    result = minimize(
        loss, np.zeros(5), method="BFGS", jac="3-point", options={"gtol": 1e-7}
    )
    assert result.success, result.message
    u, s = unpack(result.x)
    best = sensor.minimizer(prior, preference)
    np.testing.assert_allclose(best.mean, u, rtol=0, atol=1e-6)
    np.testing.assert_allclose(best.cov, s, rtol=0, atol=1e-6)
    assert sensor.prospective(prior, best, preference) == pytest.approx(
        result.fun, abs=1e-11
    )


def test_non_gaussian_mixture_gap(coupled):
    prior, sensor, preference = coupled
    best = sensor.minimizer(prior, preference)
    # Integrate the same two-component law and its channel image against
    # all four references. Use mixture log densities, even within a component.
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    grid = np.array(np.meshgrid(nodes, nodes)).reshape(2, -1).T * np.sqrt(2)
    weights = np.outer(weights, weights).ravel() / np.pi
    loc = np.array([[-0.7, 0.1], [0.35, -0.3]])
    covariance = np.array([[0.9, 0.1], [0.1, 0.7]])

    def compare(means, cov, a, b):
        x = np.concatenate([m + grid @ np.linalg.cholesky(cov).T for m in means])
        w = np.concatenate([0.3 * weights, 0.7 * weights])
        log_mix = np.logaddexp(
            np.log(0.3) + multivariate_normal.logpdf(x, means[0], cov),
            np.log(0.7) + multivariate_normal.logpdf(x, means[1], cov),
        )
        return [
            w @ (log_mix - multivariate_normal.logpdf(x, ref.mean, ref.cov))
            for ref in (a, b)
        ]

    state, excess = compare(loc, covariance, prior, best)
    out, extra = compare(
        loc @ sensor.h.T,
        sensor.h @ covariance @ sensor.h.T + sensor.noise,
        preference,
        sensor.output(best),
    )
    value = state + out + multivariate_normal(cov=sensor.noise).entropy()
    assert 0 < extra < excess
    assert value - sensor.prospective(prior, best, preference) == pytest.approx(
        excess + extra, abs=2e-12
    )


@pytest.mark.parametrize(
    "h",
    [
        np.zeros((3, 2)),
        np.array([[1.0, 2.0]]),
        np.array([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]]),
    ],
)
def test_rank_deficient_channels_and_covariance_bounds(example, coupled, h):
    prior = coupled[0]
    sensor = example.Sensor(h, np.eye(len(h)))
    c = example.Gaussian(np.ones(len(h)), np.eye(len(h)))
    best = sensor.minimizer(prior, c)
    k = np.linalg.solve(prior.cov, np.eye(2)) + h.T @ h
    np.testing.assert_allclose(
        k @ best.mean, np.linalg.solve(prior.cov, prior.mean) + h.T @ c.mean, atol=1e-12
    )
    lhs = np.linalg.solve(best.cov, np.eye(2)) + h.T @ np.linalg.solve(
        sensor.output(best).cov, h
    )
    np.testing.assert_allclose(lhs, k, rtol=0, atol=1e-11)
    lower = np.linalg.solve(k, np.eye(2))
    assert np.linalg.eigvalsh(best.cov - lower).min() > -1e-12
    assert np.linalg.eigvalsh(2 * lower - best.cov).min() > 0
    if not np.any(h):
        np.testing.assert_allclose(best.mean, prior.mean)
        np.testing.assert_allclose(best.cov, prior.cov)


def test_densities_under_coordinate_change(example, coupled):
    prior, sensor, c = coupled
    y = np.array([-0.11, 0.8])
    x = np.array([[2.0, 0.3], [0.0, -0.8]])
    z = np.array([[0.6, 0.2], [0.0, -3.0]])
    shift = np.linalg.slogdet(z)[1]

    def push(a, law):
        return example.Gaussian(a @ law.mean, a @ law.cov @ a.T)

    r = push(x, prior)
    pref = push(z, c)
    chan = example.Sensor(
        np.linalg.solve(x.T, (z @ sensor.h).T).T, z @ sensor.noise @ z.T
    )
    post = sensor.posterior(prior, y)
    b = sensor.minimizer(prior, c)
    for actual, target in [
        (chan.minimizer(r, pref), push(x, b)),
        (chan.posterior(r, z @ y), push(x, post)),
    ]:
        np.testing.assert_allclose(actual.mean, target.mean, rtol=0, atol=2e-12)
        np.testing.assert_allclose(actual.cov, target.cov, rtol=0, atol=2e-12)
    assert chan.vfe(r, push(x, b), z @ y) - sensor.vfe(prior, b, y) == pytest.approx(
        shift, abs=2e-12
    )
    assert chan.efe(r, pref) - sensor.efe(prior, c) == pytest.approx(shift, abs=2e-12)
    assert chan.prospective(r, push(x, b), pref) - sensor.prospective(
        prior, b, c
    ) == pytest.approx(shift, abs=2e-12)


def test_path_evidence_with_recursive_filter(example):
    import json

    prior, sensor, y, preference = example.trajectory()
    section = (
        example.SOURCE.read_text(encoding="utf-8")
        .split("## InitialParameterization")[1]
        .split("## Equations")[0]
    )
    raw = {
        name.strip(): json.loads(text)
        for name, text in (
            line.split("=", 1) for line in section.splitlines() if line.strip()
        )
    }
    f, h, q, r, m, p, u, actions, observations = (
        np.array(raw[k])
        for k in [
            "F",
            "H",
            "Q",
            "R",
            "prior_mean",
            "prior_cov",
            "control_matrix",
            "control_sequence",
            "observation_sequence",
        ]
    )
    score = 0.0
    for t, reading in enumerate(observations):
        if t:
            m = f @ m + u @ actions[t - 1]
            p = f @ p @ f.T + q
        pred = h @ p @ h.T + r
        score -= multivariate_normal.logpdf(reading, h @ m, pred)
        gain = np.linalg.solve(pred, h @ p).T
        m = m + gain @ (reading - h @ m)
        p = p - gain @ h @ p
    post = sensor.posterior(prior, y)
    np.testing.assert_allclose(post.mean[-len(m) :], m, rtol=0, atol=1e-12)
    np.testing.assert_allclose(post.cov[-len(m) :, -len(m) :], p, rtol=0, atol=1e-12)
    assert sensor.vfe(prior, post, y) == pytest.approx(score, abs=1e-11)
    best = sensor.minimizer(prior, preference)
    assert sensor.vfe(prior, best, y) == pytest.approx(score + best.kl(post), abs=1e-11)
    g = sensor.efe(prior, preference)
    assert g == pytest.approx(sensor.prospective(prior, prior, preference), abs=1e-12)
    j = sensor.prospective(prior, best, preference)
    assert j < g
    assert g - j == pytest.approx(
        prior.kl(best) + sensor.output(prior).kl(sensor.output(best)), abs=1e-11
    )
    out = sensor.output(prior)
    cross_entropy = (
        -multivariate_normal.logpdf(out.mean, preference.mean, preference.cov)
        + np.trace(np.linalg.solve(preference.cov, out.cov)) / 2
    )
    information = (
        np.linalg.slogdet(out.cov)[1] - np.linalg.slogdet(sensor.noise)[1]
    ) / 2
    assert g == pytest.approx(cross_entropy - information, abs=1e-11)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 2)),
        np.array([[1, 2], [0, 1]]),
        np.diag([1.0, np.inf]),
        np.diag([1.0, -1.0]),
    ],
)
def test_covariance_domain(example, bad):
    with pytest.raises(ValueError):
        example.Gaussian(np.zeros(2), bad)
    with pytest.raises(ValueError):
        example.Sensor(np.ones((2, 3)), bad)


def test_shape_refusals(example, coupled):
    prior, sensor, c = coupled
    scalar = example.Gaussian(np.ones(1), np.eye(1))
    for fn in [
        lambda: sensor.minimizer(prior, scalar),
        lambda: sensor.efe(scalar, c),
        lambda: sensor.posterior(prior, np.array([2.0])),
        lambda: sensor.vfe(prior, prior, np.array([np.nan, 2.0])),
        lambda: prior.kl(scalar),
        lambda: example.Sensor(np.ones((3, 2)), np.eye(2)),
    ]:
        with pytest.raises(ValueError):
            fn()


def test_retaining_an_old_optimum_after_a_preference_shift(example, coupled):
    prior, sensor, c = coupled
    h = sensor.h
    delta = np.array([0.4, -0.8])
    changed = example.Gaussian(c.mean + delta, c.cov)
    regret = sensor.preference_regret(prior, c, changed)
    assert 0 < regret < c.kl(changed)
    # Independent form via the KL contraction under Gaussian convolution.
    convolved = c.cov + h @ prior.cov @ h.T
    assert c.kl(changed) - regret == pytest.approx(
        0.5 * delta @ np.linalg.solve(convolved, delta), abs=1e-12
    )
    for channel in [sensor, example.Sensor(h, 4 * sensor.noise)]:
        old = channel.minimizer(prior, c)
        new = channel.minimizer(prior, changed)
        np.testing.assert_allclose(old.cov, new.cov, rtol=0, atol=1e-13)

        def gap(b, p, best, channel=channel):
            return channel.prospective(prior, b, p) - channel.prospective(
                prior, best, p
            )

        assert gap(old, changed, new) == pytest.approx(regret, abs=1e-12)
        assert gap(new, c, old) == pytest.approx(regret, abs=1e-12)
        # The square-root bound is sharp along a line of translated optima.
        translated = example.Gaussian(2 * old.mean - new.mean, old.cov)
        assert gap(translated, changed, new) == pytest.approx(4 * regret, abs=1e-12)
        for b in [prior, translated, channel.posterior(prior, delta)]:
            diff = np.sqrt(gap(b, changed, new)) - np.sqrt(gap(b, c, old))
            assert abs(diff) <= np.sqrt(regret) + 1e-12


def test_preference_changes_orthogonal_in_the_correct_metric(example, coupled):
    prior, _, c = coupled
    h = np.array([[1.0, -0.2], [0.0, 0.0]])
    channel = example.Sensor(h, np.eye(2))
    # H.T V^-1 delta vanishes although H.T delta does not.
    delta = c.cov[:, 1]
    assert np.linalg.norm(h.T @ delta) > 0.1
    other = example.Gaussian(c.mean + delta, c.cov)
    assert c.kl(other) > 0
    assert channel.preference_regret(prior, c, other) == pytest.approx(0, abs=1e-14)
    np.testing.assert_allclose(
        channel.minimizer(prior, c).mean,
        channel.minimizer(prior, other).mean,
        atol=1e-13,
    )
    widened = example.Gaussian(c.mean, 2 * c.cov)
    with pytest.raises(ValueError, match="same covariance"):
        channel.preference_regret(prior, c, widened)


def test_regret_bound_approaches_preference_kl_for_strong_signal(example):
    prior = example.Gaussian(np.zeros(2), np.eye(2))
    changed = example.Gaussian(np.ones(2), prior.cov)
    channel = example.Sensor(np.diag([1.0, 1e4]), np.eye(2))
    start = example.Gaussian(np.array([1.0, 0.0]), prior.cov)
    old = channel.minimizer(prior, start)
    new = channel.minimizer(prior, changed)
    regret = channel.preference_regret(prior, start, changed)
    assert 0.9999999 < regret / start.kl(changed) < 1
    assert old.kl(new) + channel.output(old).kl(channel.output(new)) == pytest.approx(
        regret, abs=1e-11
    )
