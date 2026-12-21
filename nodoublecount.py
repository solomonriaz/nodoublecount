"""Combine estimates from many sensors without counting anything twice.

A group of sensors follows a weather balloon. Each has its own estimate and shares it with its
neighbours. Soon everyone's estimate contains pieces of everyone else's, and nobody knows which. If
you then combine two estimates as if they were independent, the same measurement counts twice, three
times, and so on. The result looks very precise, and it is wrong.

An estimate here is a mean and a covariance, which says how uncertain the mean is and in which
direction. An estimate is honest if the real error is not larger than the covariance says.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    mean: np.ndarray
    cov: np.ndarray


def update(prior: Estimate, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> Estimate:
    """Adds a measurement z = H x + noise, with noise covariance R (the Kalman filter)."""
    S = H @ prior.cov @ H.T + R
    K = np.linalg.solve(S, H @ prior.cov).T
    left = np.eye(len(prior.mean)) - K @ H
    return Estimate(prior.mean + K @ (z - H @ prior.mean), left @ prior.cov @ left.T + K @ R @ K.T)


def predict(now: Estimate, F: np.ndarray, Q: np.ndarray) -> Estimate:
    """The estimate one step later, when x becomes F x plus noise with covariance Q."""
    return Estimate(F @ now.mean, F @ now.cov @ F.T + Q)


def _weighted(estimates: Sequence[Estimate], weights: Sequence[float]) -> Estimate:
    info = [np.linalg.inv(e.cov) for e in estimates]
    cov = np.linalg.inv(sum(w * y for w, y in zip(weights, info)))
    return Estimate(cov @ sum(w * y @ e.mean for w, y, e in zip(weights, info, estimates)), cov)


def naive(*estimates: Estimate) -> Estimate:
    """Combines the estimates as if they were independent."""
    return _weighted(estimates, [1.0] * len(estimates))


def careful(*estimates: Estimate, enough: float = 1e-3) -> Estimate:
    """Covariance intersection (Julier and Uhlmann, 1997): honest whatever the estimates share.

    The weights add up to 1, so that no information can count twice, and are chosen to make the
    result as precise as possible. Choosing them is a known problem in the design of experiments. It
    has a simple solution: multiply every weight by how useful its estimate still is. The usefulness
    of all of them is at most 1 exactly when nothing can be improved. Stopping a little early, at
    1 + `enough`, costs some precision and no honesty, as any weights that add up to 1 are safe.
    """
    info = np.stack([np.linalg.inv(e.cov) for e in estimates])
    n, weights = info.shape[1], np.full(len(estimates), 1 / len(estimates))
    for _ in range(1000):
        cov = np.linalg.inv(np.tensordot(weights, info, 1))
        useful = np.einsum("ij,kji->k", cov, info) / n
        if useful.max() <= 1 + enough:
            break
        weights *= useful
    return _weighted(estimates, weights)


def middle(a: Estimate, b: Estimate) -> Estimate:
    """Inverse covariance intersection (Noack et al., 2017). Tighter than `careful`, and honest if
    what the two share is itself an estimate that both have taken in, as in a sensor network."""
    inverse_a, inverse_b = np.linalg.inv(a.cov), np.linalg.inv(b.cov)

    def shared(w: float) -> np.ndarray:
        return np.linalg.inv(w * a.cov + (1 - w) * b.cov)

    def size(w: float) -> float:
        return -np.linalg.slogdet(inverse_a + inverse_b - shared(w))[1]

    # Golden section search, as there is a single lowest point. Every step needs one new value.
    ratio, low, high = 0.6180339887498949, 0.0, 1.0
    left, right = high - ratio, low + ratio
    at_left, at_right = size(left), size(right)
    for _ in range(25):
        if at_left < at_right:
            high, right, at_right = right, left, at_left
            left = high - ratio * (high - low)
            at_left = size(left)
        else:
            low, left, at_left = left, right, at_right
            right = low + ratio * (high - low)
            at_right = size(right)
    w = (low + high) / 2
    common = shared(w)
    cov = np.linalg.inv(inverse_a + inverse_b - common)
    return Estimate(cov @ ((inverse_a - w * common) @ a.mean + (inverse_b - (1 - w) * common) @ b.mean), cov)  # fmt: skip


def in_turn(fuse: Callable[[Estimate, Estimate], Estimate]) -> Callable[..., Estimate]:
    """Makes a rule for two estimates work for many."""

    def many(first: Estimate, *others: Estimate) -> Estimate:
        for other in others:
            first = fuse(first, other)
        return first

    return many


class World(NamedTuple):
    F: np.ndarray
    Q: np.ndarray
    H: list[np.ndarray]  # one per sensor
    R: np.ndarray
    near: list[list[int]]  # who hears whom


def balloon(sensors: int = 12, reach: int = 1) -> World:
    """A balloon with a position and a speed, in two dimensions. Every sensor measures only how far
    it is along one direction, so nobody can locate it alone. The sensors stand in a circle and hear
    the `reach` next ones on each side."""
    F = np.eye(4) + np.diag([1.0, 1.0], 2)
    Q = 0.02 * np.block([[np.eye(2) / 3, np.eye(2) / 2], [np.eye(2) / 2, np.eye(2)]])
    angles = np.pi * np.arange(sensors) / sensors
    H = [np.array([[np.cos(a), np.sin(a), 0, 0]]) for a in angles]
    near = [[(i + d) % sensors for d in range(-reach, reach + 1) if d] for i in range(sensors)]
    return World(F, Q, H, np.array([[1.0]]), near)


class Report(NamedTuple):
    error: float  # typical distance between the estimated and the true position
    claimed: float  # what the covariance says it should be
    inside: float  # how often the truth is in the region that should hold it 95% of the time
    surprise: float  # squared error in units of the covariance, 1 if the estimates are honest


def run(world: World, fuse: Callable[..., Estimate] | None, steps: int = 60, talks: int = 2, seed: int = 0) -> Report:  # fmt: skip
    """Follows the balloon. In every step each sensor measures once, and then everybody combines
    their estimate with those of their neighbours, `talks` times. Without `fuse`, a central computer
    gets all measurements, which is the best anyone can do."""
    rng = np.random.default_rng(seed)
    count, n = len(world.H), len(world.F)
    noise = np.linalg.cholesky(world.Q)
    start = Estimate(np.zeros(n), np.diag([100.0, 100.0, 1.0, 1.0]))
    x = np.sqrt(np.diag(start.cov)) * rng.normal(size=n)
    now = [start] * (count if fuse else 1)
    errors, claims, sizes = [], [], []
    for step in range(steps):
        x = world.F @ x + noise @ rng.normal(size=n)
        z = [H @ x + np.sqrt(world.R[0, 0]) * rng.normal(size=1) for H in world.H]
        now = [predict(e, world.F, world.Q) for e in now]
        if fuse is None:
            for H, value in zip(world.H, z):
                now = [update(now[0], value, H, world.R)]
        else:
            now = [update(e, value, H, world.R) for e, value, H in zip(now, z, world.H)]
            for _ in range(talks):
                now = [fuse(now[i], *(now[j] for j in world.near[i])) for i in range(count)]
        if step >= steps // 3:  # the start is a special case
            for e in now:
                off = e.mean - x
                errors.append(off[:2] @ off[:2])
                claims.append(np.trace(e.cov[:2, :2]))
                sizes.append(off @ np.linalg.solve(e.cov, off))
    limit = 9.487729036781154  # 95% of a chi-squared variable with 4 degrees of freedom
    return Report(float(np.sqrt(np.mean(errors))), float(np.sqrt(np.mean(claims))), float(np.mean(np.array(sizes) < limit)), float(np.mean(sizes) / n))  # fmt: skip
