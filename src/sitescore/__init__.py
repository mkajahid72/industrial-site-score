"""sitescore: multi-criteria site selection and suitability ranking.

Screens candidate sites against hard constraints, derives criterion weights
(direct, AHP, entropy or equal), ranks the remaining sites with TOPSIS and a
weighted sum, and tests how stable the ranking is when the weights change.
"""

from .analysis import run_analysis, screen_sites
from .config import Config, ConfigError, Criterion, load_config, parse_config
from .data import SiteTable, load_sites
from .ranking import rank_positions, topsis, weighted_sum
from .sensitivity import monte_carlo, one_at_a_time
from .weights import AHPResult, ahp_weights, entropy_weights, normalise_weights

__version__ = "0.1.0"

__all__ = [
    "AHPResult",
    "Config",
    "ConfigError",
    "Criterion",
    "SiteTable",
    "ahp_weights",
    "entropy_weights",
    "load_config",
    "load_sites",
    "monte_carlo",
    "normalise_weights",
    "one_at_a_time",
    "parse_config",
    "rank_positions",
    "run_analysis",
    "screen_sites",
    "topsis",
    "weighted_sum",
    "__version__",
]
