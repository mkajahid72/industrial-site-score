"""Tests of AHP, entropy and direct weights."""

import numpy as np
import pytest

from sitescore import ConfigError, ahp_weights, entropy_weights, normalise_weights
from sitescore.weights import RANDOM_INDEX, parse_pairwise


def test_ahp_recovers_weights_of_perfectly_consistent_matrix():
    w = np.array([0.6, 0.3, 0.1])
    matrix = w[:, None] / w[None, :]          # a_ij = w_i / w_j
    result = ahp_weights(matrix)
    assert result.weights == pytest.approx(w, abs=1e-10)
    assert result.lambda_max == pytest.approx(3.0, abs=1e-10)
    assert result.ci == pytest.approx(0.0, abs=1e-10)
    assert result.cr == pytest.approx(0.0, abs=1e-10)
    assert result.consistent is True


def test_ahp_two_criteria_by_hand():
    # A is 3 times as important as B -> weights 3/4 and 1/4, always consistent.
    result = ahp_weights([[1, 3], [1 / 3, 1]])
    assert result.weights == pytest.approx([0.75, 0.25])
    assert result.cr == 0.0


def test_ahp_slightly_inconsistent_matrix_matches_eigen_solution():
    matrix = np.array([[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]])
    result = ahp_weights(matrix)
    # For a 3 x 3 reciprocal matrix lambda_max = 1 + g + 1/g with g = (a12 * a23 / a13)^(1/3),
    # and the principal eigenvector equals the normalised row geometric means.
    g = (3 * 3 / 5) ** (1 / 3)
    assert result.lambda_max == pytest.approx(1 + g + 1 / g)
    geo = np.prod(matrix, axis=1) ** (1 / 3)
    assert result.weights == pytest.approx(geo / geo.sum())
    assert result.weights == pytest.approx([0.637, 0.258, 0.105], abs=1e-3)
    assert result.ci == pytest.approx((result.lambda_max - 3) / 2)
    assert result.cr == pytest.approx(result.ci / 0.58)
    assert 0 < result.cr < 0.10


def test_ahp_flags_inconsistent_judgements():
    # A > B, B > C but C > A: strongly intransitive.
    result = ahp_weights([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert result.cr > 0.10
    assert result.consistent is False


def test_random_index_table_and_orders_beyond_it():
    assert RANDOM_INDEX[3] == 0.58 and RANDOM_INDEX[4] == 0.90 and RANDOM_INDEX[10] == 1.49
    result = ahp_weights(np.ones((16, 16)))
    assert result.cr is None and result.consistent is None
    assert result.weights == pytest.approx(np.full(16, 1 / 16))


def test_parse_pairwise_fills_reciprocals_and_reads_fractions():
    matrix = parse_pairwise([[1, "1/2", 4], [None, 1, 3], [None, None, 1]], 3)
    assert matrix[1, 0] == pytest.approx(2.0)
    assert matrix[2, 0] == pytest.approx(0.25)
    assert matrix[2, 1] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "raw, message",
    [
        ([[1, 2, 1], [2, 1, 1], [1, 1, 1]], "not reciprocal"),
        ([[1, 2, 3], [0.5, 1, 2]], "must be 3 x 3"),
        ([[1, 0, 1], [None, 1, 1], [None, None, 1]], "must be > 0"),
        ([[2, 1, 1], [None, 1, 1], [None, None, 1]], "diagonal"),
        ([[1, None, 1], [None, 1, 1], [None, None, 1]], "or its mirror"),
        ([[1, "x", 1], [None, 1, 1], [None, None, 1]], "fraction"),
    ],
)
def test_parse_pairwise_rejects_bad_matrices(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_pairwise(raw, 3)


def test_entropy_weights_ignore_constant_criterion():
    x = [[5, 1], [5, 2], [5, 3]]
    assert entropy_weights(x) == pytest.approx([0.0, 1.0])


def test_entropy_weights_by_hand():
    # Column 1: p = (0.5, 0.5) -> e = 1, d = 0.
    # Column 2: p = (0.25, 0.75) -> e = -(0.25 ln 0.25 + 0.75 ln 0.75) / ln 2.
    # Column 3: p = (0.1, 0.9).
    x = [[1, 1, 1], [1, 3, 9]]
    e2 = -(0.25 * np.log(0.25) + 0.75 * np.log(0.75)) / np.log(2)
    e3 = -(0.1 * np.log(0.1) + 0.9 * np.log(0.9)) / np.log(2)
    d = np.array([0.0, 1 - e2, 1 - e3])
    assert entropy_weights(x) == pytest.approx(d / d.sum())
    assert entropy_weights([[2, 2], [2, 2]]) == pytest.approx([0.5, 0.5])


def test_normalise_weights():
    assert normalise_weights([2, 1, 1]) == pytest.approx([0.5, 0.25, 0.25])
    with pytest.raises(ConfigError):
        normalise_weights([0, 0])
    with pytest.raises(ConfigError):
        normalise_weights([1, -1])
