import numpy as np
import pytest

from nodoublecount import Estimate, balloon, careful, in_turn, middle, naive, predict, run, update


def spd(rng, n=3):
    a = rng.normal(size=(n, n + 2))
    return a @ a.T / n


def gains(fuse, pa, pb):
    """The result is Ka a + Kb b. Read both matrices off by feeding in unit vectors."""
    n = len(pa)
    zero = np.zeros(n)
    ka = np.stack([fuse(Estimate(e, pa), Estimate(zero, pb)).mean for e in np.eye(n)], axis=1)
    kb = np.stack([fuse(Estimate(zero, pa), Estimate(e, pb)).mean for e in np.eye(n)], axis=1)
    return ka, kb


def real_error(fuse, pa, pb, shared):
    ka, kb = gains(fuse, pa, pb)
    return ka @ pa @ ka.T + kb @ pb @ kb.T + ka @ shared @ kb.T + kb @ shared.T @ ka.T


def hides_nothing(claimed, real):
    return np.linalg.eigvalsh(claimed - real).min() > -1e-7


def test_careful_is_honest_whatever_is_shared():
    rng, fooled = np.random.default_rng(0), 0
    for _ in range(300):
        joint = spd(rng, 6)  # any two estimates with any errors in common
        pa, pb, shared = joint[:3, :3], joint[3:, 3:], joint[:3, 3:]
        claimed = careful(Estimate(np.zeros(3), pa), Estimate(np.zeros(3), pb)).cov
        assert hides_nothing(claimed, real_error(careful, pa, pb, shared))
        claimed = naive(Estimate(np.zeros(3), pa), Estimate(np.zeros(3), pb)).cov
        fooled += not hides_nothing(claimed, real_error(naive, pa, pb, shared))
    assert fooled > 200


def test_middle_is_honest_when_both_took_in_the_same_estimate():
    rng, tighter = np.random.default_rng(1), 0
    for _ in range(300):
        common, own_a, own_b = (np.linalg.inv(spd(rng)) for _ in range(3))
        pa, pb = np.linalg.inv(own_a + common), np.linalg.inv(own_b + common)
        shared = pa @ common @ pb
        a, b = Estimate(np.zeros(3), pa), Estimate(np.zeros(3), pb)
        assert hides_nothing(middle(a, b).cov, real_error(middle, pa, pb, shared))
        tighter += np.linalg.det(middle(a, b).cov) < np.linalg.det(careful(a, b).cov) - 1e-12
    assert tighter == 300


def test_the_weights_are_the_best_ones():
    """Tries all pairs of weights in small steps."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, b = (Estimate(np.zeros(3), spd(rng)) for _ in range(2))
        tried = min(
            np.linalg.det(np.linalg.inv(w * np.linalg.inv(a.cov) + (1 - w) * np.linalg.inv(b.cov)))
            for w in np.linspace(0, 1, 501)
        )
        assert np.linalg.det(careful(a, b, enough=1e-9).cov) <= tried * (1 + 1e-6)


def test_an_estimate_adds_nothing_to_itself():
    rng = np.random.default_rng(3)
    a = Estimate(rng.normal(size=3), spd(rng))
    assert careful(a, a, a).cov == pytest.approx(a.cov) and careful(a, a).mean == pytest.approx(
        a.mean
    )
    assert naive(a, a).cov == pytest.approx(a.cov / 2)


def test_independent_estimates_are_the_same_as_a_measurement():
    rng = np.random.default_rng(4)
    a, b = Estimate(rng.normal(size=3), spd(rng)), Estimate(rng.normal(size=3), spd(rng))
    measured = update(a, b.mean, np.eye(3), b.cov)
    assert naive(a, b).mean == pytest.approx(measured.mean)
    assert naive(a, b).cov == pytest.approx(measured.cov)


def test_predict():
    now = Estimate(np.array([1.0, 2.0]), np.eye(2))
    later = predict(now, np.array([[1, 1], [0, 1.0]]), np.zeros((2, 2)))
    assert later.mean.tolist() == [3, 2] and later.cov.tolist() == [[2, 1], [1, 1]]


def test_the_balloon():
    world = balloon()
    reports = {
        name: [run(world, fuse, steps=45, talks=1, seed=s) for s in range(4)]
        for name, fuse in {
            "central": None,
            "naive": naive,
            "careful": careful,
            "middle": in_turn(middle),
        }.items()
    }
    inside = {name: np.mean([r.inside for r in found]) for name, found in reports.items()}
    assert 0.9 < inside["central"] < 0.99
    assert inside["naive"] < 0.5
    assert inside["careful"] > 0.95 and inside["middle"] > 0.95
