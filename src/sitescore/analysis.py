"""The full pipeline: screen, weight, rank and test sensitivity."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import WEIGHT_METHODS, Config
from .data import SiteTable
from .errors import ConfigError
from .ranking import SCORERS, rank_positions
from .sensitivity import monte_carlo, one_at_a_time
from .weights import CR_LIMIT, ahp_weights, entropy_weights, normalise_weights

METHODS = ("topsis", "wsm", "both")


def screen_sites(table: SiteTable, config: Config) -> tuple[list[int], list[dict[str, Any]]]:
    """Apply the hard constraints.

    Returns the row indices of the sites that pass, and one entry per
    screened-out site listing every constraint it violates.
    """
    keep: list[int] = []
    screened: list[dict[str, Any]] = []
    for i, site in enumerate(table.sites):
        reasons: list[str] = []
        for j, criterion in enumerate(config.criteria):
            value = float(table.values[i, j])
            if criterion.min is not None and value < criterion.min:
                reasons.append(f"{criterion.name} = {value:g} is below the minimum {criterion.min:g}")
            if criterion.max is not None and value > criterion.max:
                reasons.append(f"{criterion.name} = {value:g} is above the maximum {criterion.max:g}")
        if reasons:
            screened.append({"site": site, "reasons": reasons})
        else:
            keep.append(i)
    return keep, screened


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman rank correlation of two untied rankings."""
    n = len(a)
    if n < 2:
        return None
    return float(1.0 - 6.0 * np.sum((a - b) ** 2) / (n * (n * n - 1)))


def run_analysis(
    table: SiteTable,
    config: Config,
    method: str = "both",
    weight_method: str | None = None,
    sensitivity: float | None = None,
    monte_carlo_draws: int = 0,
    concentration: float = 50.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Screen, weight and rank candidate sites.

    Args:
        table: Candidate sites (columns must match ``config.names``).
        config: Criteria, constraints and weighting set-up.
        method: ``"topsis"``, ``"wsm"`` or ``"both"``.
        weight_method: Overrides ``config.weight_method``
            (``direct``, ``ahp``, ``entropy`` or ``equal``).
        sensitivity: Relative weight perturbation for the one-at-a-time
            analysis (0.2 means +/-20%); ``None`` skips it.
        monte_carlo_draws: Number of Dirichlet weight draws; 0 skips it.
        concentration: Dirichlet concentration for the Monte Carlo analysis.
        seed: Random seed for the Monte Carlo analysis.

    Returns:
        A JSON-serialisable dictionary with the weights, consistency ratio,
        screened-out sites, ranking, sensitivity results and warnings.
    """
    if method not in METHODS:
        raise ConfigError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    if list(table.criteria) != config.names:
        raise ConfigError("site table columns do not match the configured criteria")
    w_method = (weight_method or config.weight_method).lower()
    if w_method not in WEIGHT_METHODS:
        raise ConfigError(f"weight method must be one of {', '.join(WEIGHT_METHODS)}, got {w_method!r}")
    warnings: list[str] = []
    n = len(config.criteria)
    benefit = config.benefit_mask

    keep, screened = screen_sites(table, config)
    sites = [table.sites[i] for i in keep]
    x = table.values[keep, :]
    if not sites:
        warnings.append("All candidate sites were screened out by the hard constraints; nothing to rank.")
    elif len(sites) == 1:
        warnings.append("Only one site passed screening; scores are not informative for a single site.")

    ahp_info: dict[str, Any] | None = None
    if w_method == "ahp":
        if config.pairwise is None:
            raise ConfigError("weight method 'ahp' needs 'weights.pairwise_matrix' in the configuration")
        result = ahp_weights(config.pairwise)
        weights = result.weights
        ahp_info = {
            "lambda_max": result.lambda_max,
            "ci": result.ci,
            "ri": result.ri,
            "cr": result.cr,
            "consistent": result.consistent,
        }
        if result.cr is None:
            warnings.append(f"No random index is tabulated for {n} criteria; the consistency ratio was not computed.")
        elif result.cr > CR_LIMIT:
            warnings.append(
                f"AHP consistency ratio CR = {result.cr:.3f} exceeds {CR_LIMIT:.2f}: the pairwise "
                f"judgements are inconsistent and should be reviewed before the weights are relied on."
            )
    elif w_method == "direct":
        missing = [c.name for c in config.criteria if c.weight is None]
        if missing:
            raise ConfigError(f"weight method 'direct' needs a 'weight' for every criterion; missing: {', '.join(missing)}")
        weights = normalise_weights([c.weight for c in config.criteria])  # type: ignore[misc]
    elif w_method == "entropy":
        if len(sites) < 2:
            raise ConfigError("weight method 'entropy' needs at least two sites that pass screening")
        if np.any(x < 0):
            raise ConfigError("weight method 'entropy' requires non-negative criterion values")
        weights = entropy_weights(x)
    else:
        weights = np.full(n, 1.0 / n)

    methods = ["topsis", "wsm"] if method == "both" else [method]
    scores: dict[str, np.ndarray] = {}
    ranks: dict[str, np.ndarray] = {}
    if sites:
        negative = [config.names[j] for j in range(n) if np.any(x[:, j] < 0)]
        if negative and "topsis" in methods:
            warnings.append(
                f"Negative values in {', '.join(negative)}: TOPSIS vector normalisation is intended for "
                f"non-negative data; interpret TOPSIS scores with care."
            )
        for m in methods:
            scores[m] = SCORERS[m](x, weights, benefit)
            ranks[m] = rank_positions(scores[m])

    primary = methods[0]
    ranking: list[dict[str, Any]] = []
    if sites:
        for i in np.argsort(ranks[primary]):
            row: dict[str, Any] = {"site": sites[i]}
            for m in methods:
                row[f"{m}_score"] = float(scores[m][i])
                row[f"{m}_rank"] = int(ranks[m][i])
            row["values"] = {name: float(x[i, j]) for j, name in enumerate(config.names)}
            ranking.append(row)

    agreement: dict[str, Any] | None = None
    if sites and len(methods) == 2:
        tops = {m: sites[int(np.argmin(ranks[m]))] for m in methods}
        agreement = {
            "topsis_top": tops["topsis"],
            "wsm_top": tops["wsm"],
            "same_top": tops["topsis"] == tops["wsm"],
            "spearman": _spearman(ranks["topsis"], ranks["wsm"]),
        }
        if not agreement["same_top"]:
            warnings.append(
                f"TOPSIS and the weighted sum disagree on the top site ({tops['topsis']} vs {tops['wsm']}); "
                f"the choice between them is sensitive to the scoring method."
            )

    oat: dict[str, Any] = {}
    mc: dict[str, Any] = {}
    if len(sites) >= 2:
        for m in methods:
            if sensitivity is not None:
                oat[m] = one_at_a_time(x, weights, benefit, sites, config.names, delta=sensitivity, method=m)
            if monte_carlo_draws:
                mc[m] = monte_carlo(
                    x, weights, benefit, sites, draws=monte_carlo_draws,
                    concentration=concentration, seed=seed, method=m,
                )
    elif sensitivity is not None or monte_carlo_draws:
        warnings.append("Sensitivity analysis skipped: fewer than two sites passed screening.")

    return {
        "note": config.note,
        "n_candidates": len(table.sites),
        "n_ranked": len(sites),
        "methods": methods,
        "criteria": [
            {
                "name": c.name,
                "label": c.label,
                "direction": c.direction,
                "weight": float(weights[j]),
                "min": c.min,
                "max": c.max,
            }
            for j, c in enumerate(config.criteria)
        ],
        "weights": {"method": w_method, "ahp": ahp_info},
        "screened_out": screened,
        "ranking": ranking,
        "method_agreement": agreement,
        "sensitivity": oat or None,
        "monte_carlo": mc or None,
        "warnings": warnings,
    }
