"""Criterion weights: direct, AHP (principal eigenvector) and entropy."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

import numpy as np

from .errors import ConfigError

#: Saaty's random consistency index RI by matrix order n.
RANDOM_INDEX: dict[int, float] = {
    1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41,
    9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}

#: Consistency ratios above this value are conventionally considered too inconsistent.
CR_LIMIT = 0.10


@dataclass(frozen=True)
class AHPResult:
    """Outcome of an AHP weight derivation.

    Attributes:
        weights: Priority vector (sums to 1).
        lambda_max: Principal eigenvalue of the comparison matrix.
        ci: Consistency index ``(lambda_max - n) / (n - 1)``.
        ri: Saaty random index for the matrix order (``None`` beyond the table).
        cr: Consistency ratio ``CI / RI`` (0 for n <= 2, ``None`` if RI is unknown).
    """

    weights: np.ndarray
    lambda_max: float
    ci: float
    ri: float | None
    cr: float | None

    @property
    def consistent(self) -> bool | None:
        """``True`` if CR <= 0.10, ``False`` if above, ``None`` if CR is unknown."""
        return None if self.cr is None else self.cr <= CR_LIMIT


def normalise_weights(weights: Sequence[float]) -> np.ndarray:
    """Scale non-negative weights so that they sum to 1."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ConfigError("weights must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ConfigError("weights must be finite and non-negative")
    total = float(w.sum())
    if total <= 0:
        raise ConfigError("at least one weight must be greater than zero")
    return w / total


def _entry(value: Any, i: int, j: int) -> float | None:
    """Parse one pairwise-matrix entry: a number, a fraction string such as "1/3", or null."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"pairwise matrix entry [{i + 1}][{j + 1}] must be a number, got {value!r}")
    try:
        number = float(Fraction(value.strip())) if isinstance(value, str) else float(value)
    except (ValueError, ZeroDivisionError, TypeError):
        raise ConfigError(
            f"pairwise matrix entry [{i + 1}][{j + 1}] must be a number or a fraction such as \"1/3\", got {value!r}"
        ) from None
    if not np.isfinite(number) or number <= 0:
        raise ConfigError(f"pairwise matrix entry [{i + 1}][{j + 1}] must be > 0, got {value!r}")
    return number


def parse_pairwise(raw: Any, n: int, tolerance: float = 0.02) -> np.ndarray:
    """Validate a pairwise comparison matrix and return it as a float array.

    Entries may be numbers or fraction strings (``"1/3"``).  An entry may be
    ``null`` if its mirror entry is given; it is then filled with the
    reciprocal, so only the upper triangle needs to be written.  The diagonal
    must be 1 (or null) and ``a[j][i]`` must equal ``1 / a[i][j]`` within
    ``tolerance`` (relative).
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != n or any(
        not isinstance(row, (list, tuple)) or len(row) != n for row in raw
    ):
        raise ConfigError(f"pairwise matrix must be {n} x {n} (one row and one column per criterion, in order)")
    parsed = [[_entry(raw[i][j], i, j) for j in range(n)] for i in range(n)]
    matrix = np.ones((n, n))
    for i in range(n):
        diagonal = parsed[i][i]
        if diagonal is not None and abs(diagonal - 1.0) > 1e-9:
            raise ConfigError(f"pairwise matrix diagonal entry [{i + 1}][{i + 1}] must be 1, got {diagonal:g}")
        for j in range(i + 1, n):
            upper, lower = parsed[i][j], parsed[j][i]
            if upper is None and lower is None:
                raise ConfigError(
                    f"pairwise matrix: give entry [{i + 1}][{j + 1}] or its mirror [{j + 1}][{i + 1}]"
                )
            if upper is None:
                upper = 1.0 / lower  # type: ignore[operator]
            elif lower is not None and abs(upper * lower - 1.0) > tolerance:
                raise ConfigError(
                    f"pairwise matrix is not reciprocal: [{i + 1}][{j + 1}] = {upper:g} but "
                    f"[{j + 1}][{i + 1}] = {lower:g} (expected {1.0 / upper:g})"
                )
            matrix[i, j] = upper
            matrix[j, i] = 1.0 / upper
    return matrix


def ahp_weights(matrix: Sequence[Sequence[float]]) -> AHPResult:
    """Derive AHP priorities from a positive reciprocal comparison matrix.

    The weights are the principal right eigenvector of the matrix, normalised
    to sum to 1.  Consistency is measured with::

        CI = (lambda_max - n) / (n - 1)        CR = CI / RI(n)

    where ``RI`` is Saaty's random index.  For ``n <= 2`` the matrix is always
    consistent and ``CR = 0``.
    """
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ConfigError("AHP comparison matrix must be square")
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ConfigError("AHP comparison matrix entries must be finite and > 0")
    n = a.shape[0]
    if n == 1:
        return AHPResult(np.array([1.0]), 1.0, 0.0, 0.0, 0.0)
    eigenvalues, eigenvectors = np.linalg.eig(a)
    k = int(np.argmax(eigenvalues.real))
    lambda_max = float(eigenvalues[k].real)
    vector = np.abs(eigenvectors[:, k].real)
    weights = vector / vector.sum()
    ci = max(0.0, (lambda_max - n) / (n - 1))
    ri = RANDOM_INDEX.get(n)
    if n <= 2:
        cr: float | None = 0.0
    elif ri is None:
        cr = None
    else:
        cr = ci / ri
    return AHPResult(weights, lambda_max, ci, ri, cr)


def entropy_weights(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    """Objective weights from the Shannon entropy of each criterion column.

    With ``m`` sites and ``p_ij = x_ij / sum_i x_ij``::

        e_j = -(1 / ln m) * sum_i p_ij ln p_ij        d_j = 1 - e_j
        w_j = d_j / sum_j d_j

    A criterion on which all sites are equal carries no information and gets
    weight 0.  If every criterion is constant, equal weights are returned.
    Values must be non-negative.
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ConfigError("entropy weights need at least two sites")
    if np.any(x < 0):
        raise ConfigError("entropy weights require non-negative criterion values")
    m, n = x.shape
    sums = x.sum(axis=0)
    p = np.divide(x, sums, out=np.full_like(x, 1.0 / m), where=sums > 0)
    logs = np.log(p, out=np.zeros_like(p), where=p > 0)
    entropy = -(p * logs).sum(axis=0) / np.log(m)
    diversity = np.clip(1.0 - entropy, 0.0, None)
    diversity[diversity < 1e-12] = 0.0
    total = float(diversity.sum())
    if total <= 0:
        return np.full(n, 1.0 / n)
    return diversity / total
