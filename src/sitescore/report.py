"""Text and JSON rendering of an analysis result."""

from __future__ import annotations

import json
from typing import Any, Sequence

_METHOD_NAMES = {"topsis": "TOPSIS", "wsm": "WSM"}
_WEIGHT_NAMES = {
    "ahp": "AHP (principal eigenvector)",
    "direct": "direct weights (normalised)",
    "entropy": "entropy weights",
    "equal": "equal weights",
}


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], align: str = "l") -> list[str]:
    """Fixed-width table.

    ``align`` holds one character per column, ``l`` or ``r``; columns beyond
    its length are right-aligned.
    """
    widths = [max([len(str(h))] + [len(str(r[i])) for r in rows]) for i, h in enumerate(headers)]

    def line(cells: Sequence[str]) -> str:
        parts = [
            str(c).ljust(widths[i]) if align[i : i + 1] == "l" else str(c).rjust(widths[i])
            for i, c in enumerate(cells)
        ]
        return "  ".join(parts).rstrip()

    return [line(headers), "  ".join("-" * w for w in widths)] + [line(r) for r in rows]


def _constraint(criterion: dict[str, Any]) -> str:
    parts = []
    if criterion["min"] is not None:
        parts.append(f">= {criterion['min']:g}")
    if criterion["max"] is not None:
        parts.append(f"<= {criterion['max']:g}")
    return " and ".join(parts) if parts else "-"


def render_text(result: dict[str, Any]) -> str:
    """Render an analysis result as a plain-text report."""
    out: list[str] = ["SITE SUITABILITY RANKING", "========================"]
    if result.get("note"):
        out.append(f"Note: {result['note']}")
    out.append(
        f"Candidate sites: {result['n_candidates']} | passed screening: {result['n_ranked']} | "
        f"screened out: {len(result['screened_out'])}"
    )
    out.append("")

    weights = result["weights"]
    out.append(f"CRITERIA AND WEIGHTS - {_WEIGHT_NAMES[weights['method']]}")
    rows = [
        [c["name"], c["direction"], f"{c['weight']:.4f}", _constraint(c)]
        for c in result["criteria"]
    ]
    out += _table(["Criterion", "Direction", "Weight", "Hard constraint"], rows, align="ll")
    ahp = weights.get("ahp")
    if ahp:
        cr = "n/a" if ahp["cr"] is None else f"{ahp['cr']:.4f}"
        verdict = {True: "acceptable (<= 0.10)", False: "TOO HIGH (> 0.10)", None: "not assessed"}[ahp["consistent"]]
        out.append(
            f"AHP consistency: lambda_max = {ahp['lambda_max']:.4f}, CI = {ahp['ci']:.4f}, "
            f"RI = {'n/a' if ahp['ri'] is None else format(ahp['ri'], '.2f')}, CR = {cr} - {verdict}"
        )
    out.append("")

    out.append("SCREENED OUT")
    if result["screened_out"]:
        for item in result["screened_out"]:
            out.append(f"  {item['site']}: " + "; ".join(item["reasons"]))
    else:
        out.append("  None.")
    out.append("")

    methods = result["methods"]
    out.append("RANKING")
    if result["ranking"]:
        headers = ["Rank", "Site"]
        for m in methods:
            headers.append(f"{_METHOD_NAMES[m]} score")
            if m != methods[0]:
                headers.append(f"{_METHOD_NAMES[m]} rank")
        rows = []
        for row in result["ranking"]:
            cells = [str(row[f"{methods[0]}_rank"]), row["site"]]
            for m in methods:
                cells.append(f"{row[f'{m}_score']:.4f}")
                if m != methods[0]:
                    cells.append(str(row[f"{m}_rank"]))
            rows.append(cells)
        out += _table(headers, rows, align="rl")
        agreement = result.get("method_agreement")
        if agreement:
            same = "agree" if agreement["same_top"] else "DISAGREE"
            rho = agreement["spearman"]
            out.append(
                f"TOPSIS and WSM {same} on the top site"
                + (f"; Spearman rank correlation between the two rankings = {rho:.3f}" if rho is not None else "")
            )
    else:
        out.append("  No sites to rank.")
    out.append("")

    if result.get("sensitivity"):
        for m, s in result["sensitivity"].items():
            out.append(f"WEIGHT SENSITIVITY ({_METHOD_NAMES[m]}) - each weight changed by +/-{s['delta']:.0%}, then renormalised")
            out.append(
                f"  Top site unchanged in {s['top_unchanged']} of {s['n_scenarios']} scenarios "
                f"({s['top_unchanged_share']:.0%}); baseline top site: {s['baseline_top']}"
            )
            out.append(f"  Full ranking unchanged in {s['order_unchanged']} of {s['n_scenarios']} scenarios")
            if s["criteria_changing_top"]:
                out.append("  Top site changes when perturbing: " + ", ".join(s["criteria_changing_top"]))
                for sc in s["scenarios"]:
                    if sc["top_changed"]:
                        out.append(f"    {sc['criterion']} {sc['change']:+.0%} -> {sc['top_site']}")
            moved = [r for r in s["rank_range"] if r["best_rank"] != r["worst_rank"]]
            if moved:
                out.append(
                    "  Rank range: "
                    + "; ".join(f"{r['site']} {r['best_rank']}-{r['worst_rank']}" for r in sorted(moved, key=lambda r: r["baseline_rank"]))
                )
            out.append("")

    if result.get("monte_carlo"):
        for m, s in result["monte_carlo"].items():
            out.append(
                f"MONTE CARLO WEIGHTS ({_METHOD_NAMES[m]}) - {s['draws']} Dirichlet draws, "
                f"concentration {s['concentration']:g}, seed {s['seed']}"
            )
            out.append(f"  Baseline top site {s['baseline_top']} ranks first in {s['baseline_top_share']:.1%} of draws")
            rows = [
                [r["site"], str(r["baseline_rank"]), f"{r['top_share']:.1%}", f"{r['mean_rank']:.2f}",
                 f"{r['best_rank']}-{r['worst_rank']}"]
                for r in sorted(s["sites"], key=lambda r: r["baseline_rank"])
            ]
            out += ["  " + line for line in _table(["Site", "Base rank", "First in", "Mean rank", "Rank range"], rows)]
            out.append("")

    if result["warnings"]:
        out.append("WARNINGS")
        out += [f"  - {w}" for w in result["warnings"]]
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def render_json(result: dict[str, Any], indent: int = 2) -> str:
    """Render an analysis result as JSON."""
    return json.dumps(result, indent=indent, ensure_ascii=False) + "\n"
