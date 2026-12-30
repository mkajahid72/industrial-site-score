# industrial-site-score

Multi-criteria site selection and suitability ranking for industrial parks,
logistics parks and economic zones.

`industrial-site-score` (Python package `sitescore`) takes a table of
candidate sites and their attributes, removes the sites that fail hard
requirements, derives criterion weights, ranks the remaining sites with two
independent methods, and reports how stable the ranking is when the weights
are changed.

## The problem it addresses

Choosing a site for an industrial park or zone means trading off attributes
that are measured in different units and pull in different directions: land
cost, access to highways, ports and rail, available power and water, the
labour catchment, flood exposure, parcel size, time to obtain approvals.
Comparisons made informally or in ad-hoc spreadsheets are hard to audit, and
it is rarely clear how much the preferred site depends on the particular
weights that were chosen. A site chosen on a fragile ranking carries more
risk of ending up as an under-used development.

This tool makes each step explicit and repeatable:

1. **Screen** sites against minimum and maximum thresholds, and record why
   each rejected site failed.
2. **Weight** the criteria, either directly, from an AHP pairwise comparison
   matrix (with a consistency check), from the data by the entropy method, or
   equally.
3. **Rank** the sites by TOPSIS and by a weighted sum, and report both.
4. **Test** the ranking: perturb each weight in turn, and optionally sample
   many weight vectors at random, to see how often the top site changes.

It supports a decision; it does not make one. The result is only as sound as
the criteria, data and judgements supplied.

## Background

Related work by the author: *"An AI-Enhanced Probabilistic Risk Screening Tool
for Industrial Megasites and Large-Scale Real Estate Developments"* (American
Journal of Data Science and Analytics, 2026).

## Install

Requires Python 3.10 or later. The only runtime dependency is `numpy`.

```bash
git clone https://github.com/mkajahid72/industrial-site-score.git
cd industrial-site-score
pip install -e .
```

Run the tests with `pip install pytest` followed by `python -m pytest -q`.

## Quickstart

The `examples/` folder contains a **synthetic, illustrative** data set: ten
invented candidate sites ("Site A" to "Site J") scored on ten criteria, and a
configuration with invented constraints and AHP judgements. None of it
describes real locations, and the weights are not recommendations.

```bash
sitescore rank examples/sites.csv --config examples/criteria.json --sensitivity 0.2
```

Output:

```text
SITE SUITABILITY RANKING
========================
Note: SYNTHETIC, ILLUSTRATIVE CONFIGURATION. The criteria, thresholds and pairwise judgements are invented for demonstration and are not recommendations for any real site-selection exercise.
Candidate sites: 10 | passed screening: 6 | screened out: 4

CRITERIA AND WEIGHTS - AHP (principal eigenvector)
Criterion          Direction  Weight  Hard constraint
-----------------  ---------  ------  ---------------
land_cost_usd_m2   cost       0.1007                -
dist_highway_km    cost       0.1627                -
dist_port_km       cost       0.0613           <= 250
dist_rail_km       cost       0.0257                -
power_mva          benefit    0.2488            >= 30
water_m3_day       benefit    0.0613                -
labour_pool_k      benefit    0.1007                -
flood_risk_index   cost       0.1627           <= 0.6
parcel_ha          benefit    0.0381            >= 80
permitting_months  cost       0.0381                -
AHP consistency: lambda_max = 10.1667, CI = 0.0185, RI = 1.49, CR = 0.0124 - acceptable (<= 0.10)

SCREENED OUT
  Site E: flood_risk_index = 0.7 is above the maximum 0.6
  Site F: power_mva = 25 is below the minimum 30
  Site H: dist_port_km = 320 is above the maximum 250
  Site I: parcel_ha = 60 is below the minimum 80

RANKING
Rank  Site    TOPSIS score  WSM score  WSM rank
----  ------  ------------  ---------  --------
   1  Site C        0.6865     0.6986         1
   2  Site G        0.6724     0.6251         2
   3  Site A        0.6655     0.6176         3
   4  Site J        0.5782     0.5216         4
   5  Site B        0.4374     0.4238         5
   6  Site D        0.3143     0.3129         6
TOPSIS and WSM agree on the top site; Spearman rank correlation between the two rankings = 1.000

WEIGHT SENSITIVITY (TOPSIS) - each weight changed by +/-20%, then renormalised
  Top site unchanged in 18 of 20 scenarios (90%); baseline top site: Site C
  Full ranking unchanged in 18 of 20 scenarios
  Top site changes when perturbing: power_mva, flood_risk_index
    power_mva -20% -> Site A
    flood_risk_index +20% -> Site A
  Rank range: Site C 1-2; Site G 2-3; Site A 1-3

WEIGHT SENSITIVITY (WSM) - each weight changed by +/-20%, then renormalised
  Top site unchanged in 20 of 20 scenarios (100%); baseline top site: Site C
  Full ranking unchanged in 18 of 20 scenarios
  Rank range: Site G 2-3; Site A 2-3
```

Adding `--monte-carlo 2000 --seed 42` appends a random-weights analysis for
each method. For TOPSIS on the example data:

```text
MONTE CARLO WEIGHTS (TOPSIS) - 2000 Dirichlet draws, concentration 50, seed 42
  Baseline top site Site C ranks first in 63.8% of draws
  Site    Base rank  First in  Mean rank  Rank range
  ------  ---------  --------  ---------  ----------
  Site C          1     63.8%       1.65         1-6
  Site G          2      3.0%       2.26         1-6
  Site A          3     32.9%       2.25         1-4
  Site J          4      0.2%       3.88         1-6
  Site B          5      0.1%       4.97         1-6
  Site D          6      0.0%       5.98         2-6
```

In this synthetic example the two methods agree on the order, but the lead of
the top site is narrow under TOPSIS: two of the twenty single-weight changes
and about a third of the random weight draws put a different site first. That
is the kind of finding the sensitivity analysis is meant to surface.

### Command-line options

```text
sitescore rank SITES --config FILE
               [--method {topsis,wsm,both}] [--weights {direct,ahp,entropy,equal}]
               [--sensitivity X] [--monte-carlo N] [--concentration C] [--seed S]
               [--json FILE] [--quiet]
sitescore ahp --config FILE
```

| Option | Meaning |
| --- | --- |
| `--config FILE` | Criteria, constraints and weights (JSON, required). |
| `--method` | Ranking method to report: `topsis`, `wsm` or `both` (default). With `both`, the table is ordered by TOPSIS. |
| `--weights` | Override the weighting method set in the configuration. |
| `--sensitivity X` | Change each weight by `+X` and `-X` (relative, `0.2` = 20%), renormalise, re-rank. |
| `--monte-carlo N` | Re-rank under `N` weight vectors drawn from a Dirichlet distribution centred on the weights. |
| `--concentration C` | Dirichlet concentration (default 50). Larger values keep the draws closer to the weights. |
| `--seed S` | Random seed, for reproducible Monte Carlo results. |
| `--json FILE` | Write the full result (including every sensitivity scenario) as JSON. |
| `--quiet` | Do not print the text report. |

`sitescore ahp` prints only the AHP weights and consistency figures for the
pairwise matrix in a configuration, which is convenient while the judgements
are being elicited.

Exit status: `0` success, `1` input error or no site left to rank.

### Python API

```python
from sitescore import load_config, load_sites, run_analysis, ahp_weights, topsis

config = load_config("examples/criteria.json")
table = load_sites("examples/sites.csv", config.names, site_column=config.site_column)
result = run_analysis(table, config, method="both", sensitivity=0.2)
print([row["site"] for row in result["ranking"]])

# The building blocks can be used on their own:
print(ahp_weights([[1, 3], [1 / 3, 1]]).weights)                 # [0.75 0.25]
print(topsis([[3, 4], [4, 3]], [0.75, 0.25], [True, True]))      # [0.25 0.75]
```

## Methods

Notation: `m` sites, `n` criteria, `x_ij` the value of site `i` on criterion
`j`, `w_j` the weight of criterion `j` with `sum_j w_j = 1`. Each criterion is
a *benefit* (higher is better) or a *cost* (lower is better).

### Screening

A site is removed if, for any criterion with a `min`, `x_ij < min`, or for
any criterion with a `max`, `x_ij > max`. All later steps (normalisation,
entropy weights, ranking, sensitivity) use only the sites that pass.

### Weights

**Direct.** The `weight` values in the configuration, divided by their sum.

**AHP.** Given a positive reciprocal pairwise comparison matrix `A`
(`a_ij` = how many times more important criterion `i` is than criterion `j`,
`a_ji = 1 / a_ij`), the weights are the principal right eigenvector of `A`,
normalised to sum to 1. With `lambda_max` the principal eigenvalue:

```text
CI = (lambda_max - n) / (n - 1)
CR = CI / RI(n)
```

`RI(n)` is Saaty's random index:

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RI | 0 | 0 | 0.58 | 0.90 | 1.12 | 1.24 | 1.32 | 1.41 | 1.45 | 1.49 | 1.51 | 1.48 | 1.56 | 1.57 | 1.59 |

A warning is issued when `CR > 0.10`. For `n <= 2` the matrix is always
consistent and `CR = 0`; for `n > 15` no `RI` is tabulated and `CR` is not
reported.

**Entropy.** Weights derived from how much each criterion differs between
sites. With `p_ij = x_ij / sum_i x_ij`:

```text
e_j = -(1 / ln m) * sum_i p_ij * ln(p_ij)
d_j = 1 - e_j
w_j = d_j / sum_j d_j
```

A criterion on which all sites are equal gets weight 0. Entropy weights
describe the data, not the decision-maker's priorities.

**Equal.** `w_j = 1 / n`.

### TOPSIS

```text
r_ij = x_ij / sqrt(sum_i x_ij^2)                 vector normalisation
v_ij = w_j * r_ij
A+_j = max_i v_ij (benefit) or min_i v_ij (cost)   ideal point
A-_j = min_i v_ij (benefit) or max_i v_ij (cost)   anti-ideal point
D+_i = sqrt(sum_j (v_ij - A+_j)^2)
D-_i = sqrt(sum_j (v_ij - A-_j)^2)
C_i  = D-_i / (D+_i + D-_i)
```

Sites are ranked by the closeness coefficient `C_i` (1 is best).

### Weighted sum (WSM)

Each criterion is min-max normalised so that 1 is always the best value:

```text
n_ij = (x_ij - min_j) / (max_j - min_j)      benefit
n_ij = (max_j - x_ij) / (max_j - min_j)      cost
S_i  = sum_j w_j * n_ij
```

A criterion on which all sites are equal is set to `n_ij = 1` for every site.

When both methods are run, the report states whether they agree on the top
site and gives the Spearman rank correlation between the two rankings,
`rho = 1 - 6 * sum_i d_i^2 / (m * (m^2 - 1))`.

### Weight sensitivity

**One at a time.** For each criterion `k` with `w_k > 0` and each sign:

```text
w'_k = w_k * (1 +/- x)
w'   = w' / sum_j w'_j
```

so the other weights keep their relative proportions. The sites are re-ranked
for each of the `2n` scenarios. The report gives the number of scenarios in
which the top site and the full ranking are unchanged, the perturbations that
change the top site, and the best and worst rank reached by each site.

**Monte Carlo.** `N` weight vectors are drawn from
`Dirichlet(c * w_1, ..., c * w_n)`, whose mean is the baseline weight vector
and whose spread is controlled by the concentration `c` (the standard
deviation of `w_j` is `sqrt(w_j * (1 - w_j) / (c + 1))`). The report gives, per
site, the share of draws in which it ranks first, its mean rank and its rank
range.

## Input reference

### Sites file (CSV)

One row per candidate site, one column per criterion, with a header row.
Blank lines and lines starting with `#` are ignored. Columns not named in the
configuration are ignored.

```csv
site,land_cost_usd_m2,dist_highway_km,power_mva
Site A,38,4.0,80
Site B,22,11.0,45
```

- The site-name column is `site_column` from the configuration; if that is
  not set, a column named `site` if there is one, otherwise the first column.
- Site names must be unique. Every criterion value must be a finite number.

### Configuration file (JSON)

```json
{
  "_note": "free text, shown in the report",
  "site_column": "site",
  "criteria": [
    {"name": "land_cost_usd_m2", "direction": "cost", "weight": 0.2},
    {"name": "power_mva", "direction": "benefit", "weight": 0.5, "min": 30},
    {"name": "flood_risk_index", "direction": "cost", "weight": 0.3, "max": 0.6}
  ],
  "weights": {
    "method": "ahp",
    "pairwise_matrix": [
      [1, "1/3", 2],
      [null, 1, 4],
      [null, null, 1]
    ]
  }
}
```

| Key | Required | Description |
| --- | --- | --- |
| `criteria[].name` | yes | Column name in the sites file. |
| `criteria[].direction` | yes | `benefit` (higher is better) or `cost` (lower is better). |
| `criteria[].weight` | for `direct` | Non-negative weight; normalised to sum to 1. |
| `criteria[].min`, `criteria[].max` | no | Hard constraints. Sites below `min` or above `max` are screened out. |
| `criteria[].label` | no | Description, kept in the JSON output. |
| `weights.method` | no | `direct`, `ahp`, `entropy` or `equal`. If omitted: `ahp` when a pairwise matrix is given, otherwise `direct` when any weight is given, otherwise `equal`. |
| `weights.pairwise_matrix` | for `ahp` | `n x n` matrix in the order of `criteria`. Entries are numbers or fraction strings such as `"1/3"`. An entry may be `null` if its mirror entry is given, so writing the upper triangle is enough. If both are given they must be reciprocal. |
| `site_column` | no | Name of the site-name column. |

## Limitations and assumptions

- The ranking reflects the criteria, data and weights supplied. The tool
  cannot tell whether an important criterion has been left out or whether a
  value is wrong.
- Both scoring methods are compensatory: a poor value on one criterion can be
  offset by good values on others. Requirements that must not be traded off
  belong in the hard constraints.
- Scores are relative to the set of sites that pass screening. Adding or
  removing a site changes the normalisation and can change the order of the
  other sites (rank reversal), with both TOPSIS and min-max weighted sum.
- Criteria are treated as independent and preferences as linear in each
  criterion. Correlated criteria (for example several distance measures)
  effectively count the same advantage more than once.
- TOPSIS vector normalisation and the entropy method assume non-negative
  values on a ratio scale. Entropy weights are refused for negative data; a
  warning is given for TOPSIS.
- Entropy weights depend on the units and zero point of each criterion and on
  which sites are in the set.
- AHP is applied to the criteria only (one level). Sites are scored from
  their measured attributes, not by pairwise comparison of sites. The 0.10
  threshold for the consistency ratio is the conventional rule of thumb.
- The sensitivity analysis varies the weights only. Uncertainty in the site
  data themselves is not modelled.
- Tied scores are ranked in the order the sites appear in the input file.
- The example data are synthetic and for illustration only.

## Licence

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 MKA Shahinoor Rahman Jahid.

To cite this software, see [CITATION.cff](CITATION.cff).
