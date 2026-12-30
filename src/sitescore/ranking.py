"""Ranking methods: TOPSIS and weighted sum with min-max normalisation."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .errors import ConfigError


def _prepare(matrix: Sequence[Sequence[float]], weights: Sequence[float], benefit: Sequence[bool]):
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    b = np.asarray(benefit, dtype=bool)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ConfigError("decision matrix must be two-dimensional with at least one site")
    if w.shape != (x.shape[1],) or b.shape != (x.shape[1],):
        raise ConfigError("weights and directions must have one entry per criterion")
    if np.any(w < 0) or w.sum() <= 0:
        raise ConfigError("weights must be non-negative with a positive sum")
    return x, w / w.sum(), b


def topsis(
    matrix: Sequence[Sequence[float]], weights: Sequence[float], benefit: Sequence[bool]
) -> np.ndarray:
    """TOPSIS closeness coefficients (0 = worst, 1 = best).

    Steps, for sites ``i`` and criteria ``j``::

        r_ij = x_ij / sqrt(sum_i x_ij^2)              (vector normalisation)
        v_ij = w_j * r_ij
        A+_j = best v_ij,  A-_j = worst v_ij          (max/min by direction)
        D+_i = sqrt(sum_j (v_ij - A+_j)^2)
        D-_i = sqrt(sum_j (v_ij - A-_j)^2)
        C_i  = D-_i / (D+_i + D-_i)

    If all sites are identical (``D+ + D- = 0``) every site scores 0.5.
    """
    x, w, b = _prepare(matrix, weights, benefit)
    norms = np.sqrt((x * x).sum(axis=0))
    r = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
    v = r * w
    ideal = np.where(b, v.max(axis=0), v.min(axis=0))
    anti = np.where(b, v.min(axis=0), v.max(axis=0))
    d_plus = np.sqrt(((v - ideal) ** 2).sum(axis=1))
    d_minus = np.sqrt(((v - anti) ** 2).sum(axis=1))
    total = d_plus + d_minus
    return np.divide(d_minus, total, out=np.full(x.shape[0], 0.5), where=total > 0)


def minmax_normalise(matrix: Sequence[Sequence[float]], benefit: Sequence[bool]) -> np.ndarray:
    """Min-max normalise each criterion to [0, 1], with 1 always the best value.

    Benefit: ``(x - min) / (max - min)``; cost: ``(max - x) / (max - min)``.
    A criterion on which all sites are equal is set to 1 for every site.
    """
    x = np.asarray(matrix, dtype=float)
    b = np.asarray(benefit, dtype=bool)
    low, high = x.min(axis=0), x.max(axis=0)
    span = high - low
    up = np.divide(x - low, span, out=np.ones_like(x), where=span > 0)
    down = np.divide(high - x, span, out=np.ones_like(x), where=span > 0)
    return np.where(b, up, down)


def weighted_sum(
    matrix: Sequence[Sequence[float]], weights: Sequence[float], benefit: Sequence[bool]
) -> np.ndarray:
    """Weighted-sum scores ``S_i = sum_j w_j * n_ij`` on min-max normalised values."""
    x, w, b = _prepare(matrix, weights, benefit)
    return minmax_normalise(x, b) @ w


def rank_positions(scores: Sequence[float]) -> np.ndarray:
    """Ranks (1 = best) for scores where higher is better.

    Scores are compared after rounding to 12 decimals; ties are broken by
    input order so that the result is deterministic.
    """
    s = np.round(np.asarray(scores, dtype=float), 12)
    order = np.argsort(-s, kind="stable")
    ranks = np.empty(len(s), dtype=int)
    ranks[order] = np.arange(1, len(s) + 1)
    return ranks


SCORERS = {"topsis": topsis, "wsm": weighted_sum}
