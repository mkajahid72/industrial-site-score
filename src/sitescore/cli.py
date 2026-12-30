"""Command-line interface: ``sitescore rank ...`` and ``sitescore ahp ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .analysis import METHODS, run_analysis
from .config import WEIGHT_METHODS, load_config
from .data import load_sites
from .errors import ConfigError
from .report import render_json, render_text
from .weights import CR_LIMIT, ahp_weights


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="sitescore",
        description="Multi-criteria site selection and suitability ranking for industrial parks and economic zones.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    rank = sub.add_parser("rank", help="screen and rank candidate sites")
    rank.add_argument("sites", help="CSV of candidate sites (one row per site, one column per criterion)")
    rank.add_argument("--config", required=True, help="JSON file with criteria, constraints and weights")
    rank.add_argument("--method", choices=METHODS, default="both", help="ranking method (default: both)")
    rank.add_argument("--weights", choices=WEIGHT_METHODS, help="override the weighting method set in the config")
    rank.add_argument("--sensitivity", type=float, metavar="X", help="perturb each weight by +/-X (e.g. 0.2 = 20%%) and re-rank")
    rank.add_argument("--monte-carlo", type=int, default=0, metavar="N", help="re-rank under N Dirichlet-perturbed weight vectors")
    rank.add_argument("--concentration", type=float, default=50.0, help="Dirichlet concentration for --monte-carlo (default: 50)")
    rank.add_argument("--seed", type=int, help="random seed for --monte-carlo")
    rank.add_argument("--json", metavar="FILE", help="also write the full result as JSON")
    rank.add_argument("--quiet", action="store_true", help="do not print the text report")

    ahp = sub.add_parser("ahp", help="show AHP weights and consistency for the pairwise matrix in a config")
    ahp.add_argument("--config", required=True, help="JSON file with criteria and weights.pairwise_matrix")
    return parser


def _run_ahp(config_path: str) -> int:
    config = load_config(config_path)
    if config.pairwise is None:
        raise ConfigError(f"{config_path}: no 'weights.pairwise_matrix' found")
    result = ahp_weights(config.pairwise)
    width = max(len(n) for n in config.names)
    for name, weight in zip(config.names, result.weights):
        print(f"{name.ljust(width)}  {weight:.4f}")
    cr = "n/a" if result.cr is None else f"{result.cr:.4f}"
    print(f"lambda_max = {result.lambda_max:.4f}, CI = {result.ci:.4f}, CR = {cr}")
    if result.cr is not None and result.cr > CR_LIMIT:
        print(f"WARNING: CR exceeds {CR_LIMIT:.2f}; review the pairwise judgements.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "ahp":
            return _run_ahp(args.config)
        if args.monte_carlo < 0:
            raise ConfigError("--monte-carlo must be >= 0")
        config = load_config(args.config)
        table = load_sites(args.sites, config.names, site_column=config.site_column)
        result = run_analysis(
            table,
            config,
            method=args.method,
            weight_method=args.weights,
            sensitivity=args.sensitivity,
            monte_carlo_draws=args.monte_carlo,
            concentration=args.concentration,
            seed=args.seed,
        )
        if not args.quiet:
            sys.stdout.write(render_text(result))
        if args.json:
            Path(args.json).write_text(render_json(result), encoding="utf-8")
    except (ConfigError, OSError) as exc:
        print(f"sitescore: error: {exc}", file=sys.stderr)
        return 1
    return 0 if result["ranking"] else 1


if __name__ == "__main__":
    sys.exit(main())
