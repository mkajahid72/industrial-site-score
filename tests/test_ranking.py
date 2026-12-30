"""Tests of TOPSIS, the weighted sum and ranking."""

import math

import numpy as np
import pytest

from sitescore import rank_positions, topsis, weighted_sum
from sitescore.ranking import minmax_normalise


def test_topsis_two_sites_by_hand():
    # Column norms are 5 (3-4-5 triangle): r = [[0.6, 0.8], [0.8, 0.6]].
    # Weights 0.75 / 0.25, both benefit: v = [[0.45, 0.20], [0.60, 0.15]].
    # Ideal (0.60, 0.20), anti-ideal (0.45, 0.15).
    # Site 1: D+ = 0.15, D- = 0.05 -> C = 0.25.  Site 2: D+ = 0.05, D- = 0.15 -> C = 0.75.
    scores = topsis([[3, 4], [4, 3]], [0.75, 0.25], [True, True])
    assert scores == pytest.approx([0.25, 0.75])


def test_topsis_three_sites_with_cost_criterion_by_hand():
    # Criterion 1 benefit, criterion 2 cost, equal weights.
    # x = [[3, 4], [4, 3], [0, 0]]; norms 5 and 5; v = [[.3, .4], [.4, .3], [0, 0]].
    # Ideal = (0.4, 0.0); anti-ideal = (0.0, 0.4).
    x = [[3, 4], [4, 3], [0, 0]]
    scores = topsis(x, [0.5, 0.5], [True, False])
    d_plus = [math.hypot(0.1, 0.4), math.hypot(0.0, 0.3), math.hypot(0.4, 0.0)]
    d_minus = [math.hypot(0.3, 0.0), math.hypot(0.4, 0.1), math.hypot(0.0, 0.4)]
    expected = [m / (p + m) for p, m in zip(d_plus, d_minus)]
    assert scores == pytest.approx(expected)
    assert list(rank_positions(scores)) == [3, 1, 2]


def test_topsis_is_scale_invariant_and_normalises_weights():
    x = np.array([[10.0, 200.0, 3.0], [12.0, 150.0, 2.0], [8.0, 260.0, 4.0]])
    benefit = [True, False, True]
    base = topsis(x, [0.5, 0.3, 0.2], benefit)
    assert topsis(x * [1000, 0.01, 7], [0.5, 0.3, 0.2], benefit) == pytest.approx(base)
    assert topsis(x, [5, 3, 2], benefit) == pytest.approx(base)


def test_weighted_sum_by_hand():
    # Benefit column 10, 20, 30 -> 0, 0.5, 1.  Cost column 4, 2, 8 -> 2/3, 1, 0.
    x = [[10, 4], [20, 2], [30, 8]]
    assert minmax_normalise(x, [True, False]) == pytest.approx(np.array([[0, 2 / 3], [0.5, 1], [1, 0]]))
    scores = weighted_sum(x, [0.6, 0.4], [True, False])
    assert scores == pytest.approx([0.4 * 2 / 3, 0.6 * 0.5 + 0.4, 0.6])
    assert list(rank_positions(scores)) == [3, 1, 2]


def test_constant_criterion_does_not_change_order():
    x = np.array([[10, 7], [20, 7], [30, 7]])
    assert list(rank_positions(weighted_sum(x, [0.5, 0.5], [True, True]))) == [3, 2, 1]
    assert list(rank_positions(topsis(x, [0.5, 0.5], [True, True]))) == [3, 2, 1]


def test_identical_sites_score_equally():
    x = [[1, 2], [1, 2]]
    assert topsis(x, [0.5, 0.5], [True, False]) == pytest.approx([0.5, 0.5])
    assert list(rank_positions(topsis(x, [0.5, 0.5], [True, False]))) == [1, 2]


def test_dominated_site_never_outranks_dominating_site():
    rng = np.random.default_rng(7)
    for _ in range(200):
        m, n = int(rng.integers(3, 8)), int(rng.integers(2, 7))
        x = rng.uniform(1, 100, size=(m, n))
        benefit = rng.random(n) < 0.5
        weights = rng.dirichlet(np.ones(n))
        # Make site 0 dominate site 1: better or equal on every criterion.
        gain = rng.uniform(0, 10, size=n)
        x[0] = np.where(benefit, x[1] + gain, np.maximum(x[1] - gain, 0.1))
        for scorer in (topsis, weighted_sum):
            scores = scorer(x, weights, benefit)
            assert scores[0] >= scores[1] - 1e-12
            ranks = rank_positions(scores)
            assert ranks[0] < ranks[1]


def test_rank_positions_ties_use_input_order():
    assert list(rank_positions([0.5, 0.9, 0.5, 0.1])) == [2, 1, 3, 4]
