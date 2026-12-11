"""Locate a shared radial origin using the real E-surface geometry."""

from itertools import combinations
from math import sqrt

import numpy as np


def _interval_minimum(function, lo, hi):
    """Minimize a convex function on a bounded interval by golden-section search."""
    ratio = (sqrt(5) - 1) / 2
    left = hi - ratio * (hi - lo)
    right = lo + ratio * (hi - lo)
    left_value, right_value = function(left), function(right)
    for _ in range(56):
        if left_value <= right_value:
            hi, right, right_value = right, left, left_value
            left = hi - ratio * (hi - lo)
            left_value = function(left)
        else:
            lo, left, left_value = left, right, right_value
            right = lo + ratio * (hi - lo)
            right_value = function(right)
    return (lo + hi) / 2


def default_counterterm_origin(context):
    """Choose an interior point for the active real E-surfaces where possible.

    Appendix C locates the contact point during a scan. At fixed kinematics
    we minimize the largest normalized two-propagator energy on the line or
    plane spanned by the offsets. A value below one puts the point inside all
    selected surfaces.
    """
    offsets = np.asarray(context.get_qs()) + context.origin
    spatial = offsets[:, 1:]
    masses = np.abs(np.real(context.masses))
    i, j = np.triu_indices(3, k=1)
    gaps = np.abs(offsets[i, 0] - offsets[j, 0])
    separations = spatial[j] - spatial[i]
    active = gaps**2 > (masses[i] + masses[j]) ** 2 + (separations**2).sum(axis=1)
    i, j, gaps = i[active], j[active], gaps[active]

    def ratios(point, offsets):
        energies = np.sqrt(((offsets - point) ** 2).sum(axis=1) + masses**2)
        return (energies[i] + energies[j]) / gaps

    if not gaps.size or ratios(np.zeros(3), spatial).max() < 1:
        return np.zeros(3)
    if gaps.size == 1:
        a, b = i[0], j[0]
        total_mass = masses[a] + masses[b]
        fraction = masses[a] / total_mass if total_mass else 0.5
        return spatial[a] + fraction * (spatial[b] - spatial[a])

    # Orthogonal projection and clamping to this box can only reduce distances
    # to the offsets. The routing includes zero, so at most two axes are needed.
    _, singular, axes = np.linalg.svd(spatial, full_matrices=False)
    rank = np.count_nonzero(singular > 3 * np.finfo(float).eps * singular[0])
    basis = axes[:rank]
    projected = spatial @ basis.T
    lower, upper = projected.min(axis=0), projected.max(axis=0)

    def fit(pairs):
        def score(*point):
            return ratios(point, projected)[pairs].max()

        if rank == 1:
            return np.array([_interval_minimum(score, lower[0], upper[0])])

        def best_y(x):
            return _interval_minimum(lambda y: score(x, y), lower[1], upper[1])

        x = _interval_minimum(lambda x: score(x, best_y(x)), lower[0], upper[0])
        return np.array([x, best_y(x)])

    point = fit(slice(None))
    if gaps.size == 3 and ratios(point, projected).max() > 1 + 1e-12:
        # A disjoint surface need not share the origin of an intersecting pair.
        candidates = []
        for pair in combinations(range(3), 2):
            pair = list(pair)
            candidate = fit(pair)
            if ratios(candidate, projected)[pair].max() < 1:
                candidates.append(candidate)
        if candidates:
            point = min(
                candidates, key=lambda candidate: ratios(candidate, projected).max()
            )
    return point @ basis
