"""Weight sensitivity analysis: one-at-a-time perturbation and Monte Carlo."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .errors import ConfigError
from .ranking import SCORERS, rank_positions


def _scorer(method: str):
    if method not in SCORERS:
        raise ConfigError(f"method must be one of {', '.join(SCORERS)}, got {method!r}")
    return SCORERS[method]


def one_at_a_time(
    matrix: Sequence[Sequence[float]],
    weights: Sequence[float],
    benefit: Sequence[bool],
    sites: Sequence[str],
    criteria: Sequence[str],
    delta: float = 0.2,
    method: str = "topsis",
) -> dict[str, Any]:
    """Perturb each weight by ``+delta`` and ``-delta`` (relative) and re-rank.

    For criterion ``k`` the perturbed weight is ``w_k * (1 +/- delta)``; the
    whole vector is then renormalised to sum to 1, so the other weights keep
    their proportions.  Criteria with zero weight are skipped.

    Returns a dictionary with one entry per scenario (top site, whether the
    top site changed, largest rank shift of any site), the share of scenarios
    in which the top site is unchanged, the criteria whose perturbation
    changes the top site, and the best/worst rank each site reaches.
    """
    if not 0 < delta < 1:
        raise ConfigError(f"sensitivity delta must be between 0 and 1 (e.g. 0.2 for +/-20%), got {delta}")
    score = _scorer(method)
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    base_ranks = rank_positions(score(x, w, benefit))
    base_top = sites[int(np.argmin(base_ranks))]
    low, high = base_ranks.copy(), base_ranks.copy()
    scenarios: list[dict[str, Any]] = []
    for k, name in enumerate(criteria):
        if w[k] <= 0:
            continue
        for change in (-delta, delta):
            perturbed = w.copy()
            perturbed[k] = w[k] * (1 + change)
            perturbed /= perturbed.sum()
            ranks = rank_positions(score(x, perturbed, benefit))
            top = sites[int(np.argmin(ranks))]
            low, high = np.minimum(low, ranks), np.maximum(high, ranks)
            scenarios.append(
                {
                    "criterion": name,
                    "change": change,
                    "weight": float(perturbed[k]),
                    "top_site": top,
                    "top_changed": top != base_top,
                    "max_rank_shift": int(np.max(np.abs(ranks - base_ranks))),
                    "ranking": [sites[i] for i in np.argsort(ranks)],
                }
            )
    unchanged = sum(not s["top_changed"] for s in scenarios)
    return {
        "method": method,
        "delta": delta,
        "baseline_top": base_top,
        "n_scenarios": len(scenarios),
        "top_unchanged": unchanged,
        "top_unchanged_share": unchanged / len(scenarios) if scenarios else 1.0,
        "order_unchanged": sum(s["max_rank_shift"] == 0 for s in scenarios),
        "criteria_changing_top": sorted({s["criterion"] for s in scenarios if s["top_changed"]}, key=list(criteria).index),
        "rank_range": [
            {"site": site, "baseline_rank": int(base_ranks[i]), "best_rank": int(low[i]), "worst_rank": int(high[i])}
            for i, site in enumerate(sites)
        ],
        "scenarios": scenarios,
    }


def monte_carlo(
    matrix: Sequence[Sequence[float]],
    weights: Sequence[float],
    benefit: Sequence[bool],
    sites: Sequence[str],
    draws: int = 1000,
    concentration: float = 50.0,
    seed: int | None = None,
    method: str = "topsis",
) -> dict[str, Any]:
    """Re-rank under random weights drawn around the baseline weights.

    Weights are drawn from a Dirichlet distribution with parameters
    ``alpha_j = concentration * w_j``.  Its mean is the baseline weight
    vector; a larger ``concentration`` keeps the draws closer to it (the
    standard deviation of weight ``j`` is
    ``sqrt(w_j * (1 - w_j) / (concentration + 1))``).  Criteria with zero
    weight stay at zero.

    Returns, per site, the share of draws in which it ranks first, its mean
    rank and its best and worst rank, plus the share of draws in which the
    baseline top site stays first.
    """
    if draws < 1:
        raise ConfigError("monte carlo draws must be >= 1")
    if concentration <= 0:
        raise ConfigError("monte carlo concentration must be > 0")
    score = _scorer(method)
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    positive = w > 0
    samples = np.zeros((draws, len(w)))
    samples[:, positive] = rng.dirichlet(concentration * w[positive], size=draws)
    base_ranks = rank_positions(score(x, w, benefit))
    base_top = int(np.argmin(base_ranks))
    all_ranks = np.array([rank_positions(score(x, sample, benefit)) for sample in samples])
    top_share = (all_ranks == 1).mean(axis=0)
    return {
        "method": method,
        "draws": int(draws),
        "concentration": float(concentration),
        "seed": seed,
        "baseline_top": sites[base_top],
        "baseline_top_share": float(top_share[base_top]),
        "sites": [
            {
                "site": site,
                "baseline_rank": int(base_ranks[i]),
                "top_share": float(top_share[i]),
                "mean_rank": float(all_ranks[:, i].mean()),
                "best_rank": int(all_ranks[:, i].min()),
                "worst_rank": int(all_ranks[:, i].max()),
            }
            for i, site in enumerate(sites)
        ],
    }
