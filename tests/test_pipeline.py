"""Tests of configuration, screening, sensitivity analysis and the CLI."""

import json
from pathlib import Path

import numpy as np
import pytest

from sitescore import (
    ConfigError,
    SiteTable,
    load_config,
    load_sites,
    monte_carlo,
    one_at_a_time,
    parse_config,
    run_analysis,
    screen_sites,
)
from sitescore.cli import main
from sitescore.report import render_text

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SITES = EXAMPLES / "sites.csv"
CONFIG = EXAMPLES / "criteria.json"


def small_case():
    config = parse_config(
        {
            "criteria": [
                {"name": "cost", "direction": "cost", "weight": 2, "max": 100},
                {"name": "power", "direction": "benefit", "weight": 1, "min": 10},
                {"name": "area", "direction": "benefit", "weight": 1},
            ]
        }
    )
    table = SiteTable(
        ["Site A", "Site B", "Site C", "Site D"],
        config.names,
        np.array([[50, 40, 100], [80, 60, 300], [120, 90, 500], [40, 5, 200]], dtype=float),
    )
    return table, config


def test_screening_reports_every_violated_constraint():
    table, config = small_case()
    keep, screened = screen_sites(table, config)
    assert keep == [0, 1]
    assert [s["site"] for s in screened] == ["Site C", "Site D"]
    assert screened[0]["reasons"] == ["cost = 120 is above the maximum 100"]
    assert screened[1]["reasons"] == ["power = 5 is below the minimum 10"]


def test_screened_sites_do_not_affect_ranking_and_direct_weights_are_normalised():
    table, config = small_case()
    result = run_analysis(table, config)
    assert result["weights"]["method"] == "direct"
    assert [c["weight"] for c in result["criteria"]] == pytest.approx([0.5, 0.25, 0.25])
    assert {r["site"] for r in result["ranking"]} == {"Site A", "Site B"}
    # WSM by hand on the two remaining sites: A = 0.5 (best cost), B = 0.25 + 0.25.
    by_site = {r["site"]: r for r in result["ranking"]}
    assert by_site["Site A"]["wsm_score"] == pytest.approx(0.5)
    assert by_site["Site B"]["wsm_score"] == pytest.approx(0.5)


def test_all_sites_screened_out_gives_warning_not_crash():
    table, config = small_case()
    table.values[:, 0] = 500
    result = run_analysis(table, config, sensitivity=0.2)
    assert result["ranking"] == []
    assert any("screened out" in w for w in result["warnings"])
    assert "No sites to rank" in render_text(result)


def test_weight_method_selection_and_override():
    table, config = small_case()
    assert [c["weight"] for c in run_analysis(table, config, weight_method="equal")["criteria"]] == pytest.approx([1 / 3] * 3)
    entropy = run_analysis(table, config, weight_method="entropy")
    assert sum(c["weight"] for c in entropy["criteria"]) == pytest.approx(1.0)
    with pytest.raises(ConfigError, match="pairwise_matrix"):
        run_analysis(table, config, weight_method="ahp")


def test_inconsistent_ahp_matrix_produces_cr_warning():
    config = parse_config(
        {
            "criteria": [{"name": n, "direction": "benefit"} for n in ("a", "b", "c")],
            "weights": {"pairwise_matrix": [[1, 9, "1/9"], [None, 1, 9], [None, None, 1]]},
        }
    )
    assert config.weight_method == "ahp"
    table = SiteTable(["Site A", "Site B"], config.names, np.array([[1, 2, 3], [3, 2, 1]], dtype=float))
    result = run_analysis(table, config)
    assert result["weights"]["ahp"]["cr"] > 0.10
    assert any("consistency ratio" in w for w in result["warnings"])


@pytest.mark.parametrize(
    "data, message",
    [
        ({"criteria": []}, "non-empty list"),
        ({"criteria": [{"name": "a", "direction": "up"}]}, "direction"),
        ({"criteria": [{"name": "a", "direction": "cost", "min": 5, "max": 1}]}, "greater than max"),
        ({"criteria": [{"name": "a", "direction": "cost"}, {"name": "a", "direction": "cost"}]}, "more than once"),
        ({"criteria": [{"name": "a", "direction": "cost", "wieght": 1}]}, "unknown key"),
        ({"criteria": [{"name": "a", "direction": "cost"}], "weights": {"method": "magic"}}, "weights.method"),
    ],
)
def test_config_validation_messages(data, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_site_csv_validation(tmp_path):
    path = tmp_path / "sites.csv"
    path.write_text("site,a,b\nSite A,1,2\nSite B,x,4\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a number"):
        load_sites(path, ["a", "b"])
    with pytest.raises(ConfigError, match="not found: c"):
        load_sites(path, ["a", "c"])
    path.write_text("site,a\nSite A,1\nSite A,2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate site name"):
        load_sites(path, ["a"])


def test_one_at_a_time_detects_fragile_and_robust_rankings():
    sites, criteria = ["Site A", "Site B"], ["c1", "c2"]
    x = [[10, 0], [0, 10]]
    # Near-equal weights: a 20% swing of either weight flips the winner in half of the scenarios.
    fragile = one_at_a_time(x, [0.52, 0.48], [True, True], sites, criteria, delta=0.2, method="wsm")
    assert fragile["baseline_top"] == "Site A"
    assert fragile["n_scenarios"] == 4
    assert fragile["top_unchanged"] == 2
    assert fragile["criteria_changing_top"] == ["c1", "c2"]
    changed = {(s["criterion"], s["change"]) for s in fragile["scenarios"] if s["top_changed"]}
    assert changed == {("c1", -0.2), ("c2", 0.2)}
    # Perturbed weight by hand: 0.52 * 0.8 / (0.52 * 0.8 + 0.48).
    first = fragile["scenarios"][0]
    assert first["weight"] == pytest.approx(0.416 / 0.896)
    robust = one_at_a_time(x, [0.8, 0.2], [True, True], sites, criteria, delta=0.2, method="wsm")
    assert robust["top_unchanged_share"] == 1.0 and robust["criteria_changing_top"] == []
    with pytest.raises(ConfigError):
        one_at_a_time(x, [0.5, 0.5], [True, True], sites, criteria, delta=1.5)


def test_monte_carlo_is_reproducible_and_consistent():
    sites = ["Site A", "Site B", "Site C"]
    x = [[10, 2, 5], [6, 6, 6], [2, 10, 4]]
    kwargs = dict(matrix=x, weights=[0.5, 0.3, 0.2], benefit=[True, True, True], sites=sites, draws=300)
    first = monte_carlo(seed=1, **kwargs)
    again = monte_carlo(seed=1, **kwargs)
    other = monte_carlo(seed=2, **kwargs)
    assert first == again
    assert first["sites"] != other["sites"]
    assert sum(s["top_share"] for s in first["sites"]) == pytest.approx(1.0)
    assert sum(s["mean_rank"] for s in first["sites"]) == pytest.approx(6.0)   # 1 + 2 + 3
    assert first["baseline_top_share"] == first["sites"][0]["top_share"]
    # A dominated site can never rank first under any weights.
    dominated = monte_carlo(x + [[1, 1, 1]], [0.5, 0.3, 0.2], [True, True, True], sites + ["Site D"], draws=200, seed=3)
    assert dominated["sites"][3]["top_share"] == 0.0 and dominated["sites"][3]["best_rank"] == 4


def test_example_files_end_to_end():
    config = load_config(CONFIG)
    table = load_sites(SITES, config.names, site_column=config.site_column)
    result = run_analysis(table, config, sensitivity=0.2, monte_carlo_draws=200, seed=42)
    assert result["n_candidates"] == 10
    assert result["n_ranked"] + len(result["screened_out"]) == 10
    assert sum(c["weight"] for c in result["criteria"]) == pytest.approx(1.0)
    assert result["weights"]["ahp"]["cr"] < 0.10
    assert [r["topsis_rank"] for r in result["ranking"]] == list(range(1, result["n_ranked"] + 1))
    assert set(result["sensitivity"]) == {"topsis", "wsm"}
    json.dumps(result)  # must be serialisable


def test_cli_rank_and_ahp(tmp_path, capsys):
    out = tmp_path / "out.json"
    code = main(["rank", str(SITES), "--config", str(CONFIG), "--method", "topsis", "--sensitivity", "0.2", "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "RANKING" in text and "SCREENED OUT" in text and "WEIGHT SENSITIVITY (TOPSIS)" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["methods"] == ["topsis"] and "wsm_score" not in data["ranking"][0]
    assert main(["ahp", "--config", str(CONFIG)]) == 0
    assert "lambda_max" in capsys.readouterr().out
    assert main(["rank", str(tmp_path / "missing.csv"), "--config", str(CONFIG)]) == 1
    assert "file not found" in capsys.readouterr().err
