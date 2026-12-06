# Causal impact platform for operational policy rollouts

**Decision this supports:** should a new warehouse/station scheduling policy roll out to more stations, and
for which cohorts and kinds of station? The platform cleans a station-week panel, estimates the effect of a
staggered rollout on cost per unit with seven estimators, checks whether the design can be trusted, validates
the observational methods against a real randomized experiment, and writes a versioned, read-only
recommendation. A person approves any rollout.

> Station data is synthetic (with a known true effect). The real-data validation uses the public Hillstrom
> e-mail experiment. No number here is a realised operational saving.

**Headline (measured):** the primary cohort-time DiD estimates **-0.185 $/unit** (95% CI -0.202 to -0.169)
against a simulated truth of -0.179, all design gates pass, and the decision is `ROLL_OUT` for every cohort and
size band. On the real Hillstrom experiment, AIPW removed **77%** of the naive bias in visit rate.

Read next: [scientific memo](reports/scientific_memo.md) (DAG, estimands, identification assumptions, which
estimate is trusted, rollout by cohort) · [business memo](reports/business_memo.md) ·
[design memo](docs/design_memo.md) · [runbook](RUNBOOK.md) · sample report in `artifacts/sample_run/`.

## What it does

| Step | What | Why |
|---|---|---|
| Clean | `cleaning.py`: out-of-range weeks, duplicate station-weeks (keep first), missing outcomes, zero/negative eligible units, impossible labour hours | every rule is counted and shown in the report; rows are dropped, never imputed |
| Contract | `contracts.py`: required columns, unique keys, constant adoption date, cohorts with a pre-period, never-treated controls, finite outcomes | fails loudly (exit code 2) |
| Panel estimators | naive pre/post, TWFE (CR1 by station), cohort-time DiD (Callaway-Sant'Anna style, cluster bootstrap) | DiD is the primary, decision-grade estimate |
| Station-level estimators | naive difference, regression adjustment (OLS, CR1 by station), IPW (Hajek), AIPW (doubly robust) on pre-period covariates | selection-on-observables cross-check; logistic propensity by IRLS in numpy |
| Diagnostics | pre-trend joint test, placebo adoption date, covariate SMDs, event study, propensity overlap, trimming, ESS, weighted balance | gates block the decision when the design fails |
| Sensitivity | linear differential-trend breakdown slope (DiD); E-value and omitted-confounder grid (cross-section) | how wrong would the assumptions have to be? |
| Real-data validation | Hillstrom RCT benchmark vs naive / regression / IPW / AIPW on a deliberately confounded subsample | LaLonde-style "does the method recover the experimental answer?" |
| Decide | `ROLL_OUT` / `DO_NOT_ROLL_OUT` / `INCONCLUSIVE` / `HOLD_DESIGN_FAILED`, overall and per cohort and size segment | read-only recommendation |

## Results

All numbers come from the committed sample run `artifacts/sample_run/40df442fb660/results.json`
(package 0.2.0) and from `artifacts/monte_carlo/mc_200.json`.

### Sample run (synthetic panel, 120 stations x 78 weeks, 6 injected bad records per cleaning rule)

**Cleaning:** 9,372 rows in, 30 dropped (0.32%), 9,342 out. Each rule removed exactly its 6 injected rows
(`out_of_range_week`, `duplicate_station_week`, `missing_outcome`, `nonpositive_eligible_units`,
`impossible_labor_hours`). The contract passed with a warning for 18 missing station-weeks (0.2%).

**Estimators** (outcome: cost per unit; negative = cheaper; each is scored against the truth of its own estimand)

| Estimator | Role | Estimand | Estimate | 95% CI | Truth | Error |
|---|---|---|---:|---|---:|---:|
| Naive pre/post (adopters only) | baseline | ATT, all post weeks | -0.220 | – | -0.179 | -0.041 |
| Two-way fixed effects (CR1) | common default | ATT, all post weeks | -0.167 | -0.175 to -0.159 | -0.179 | +0.012 |
| **Cohort-time DiD (bootstrap)** | **primary** | ATT, all post weeks | **-0.185** | **-0.202 to -0.169** | -0.179 | -0.006 |
| Naive difference (station level) | baseline | ATT, weeks >= 54 | -0.221 | -0.243 to -0.200 | -0.183 | -0.038 |
| Regression adjustment (OLS, CR1) | selection on observables | ATT, weeks >= 54 | -0.182 | -0.194 to -0.171 | -0.183 | +0.001 |
| IPW, Hajek (trimmed) | selection on observables | trimmed ATT, weeks >= 54 | -0.163 | -0.188 to -0.142 | -0.172 | +0.009 |
| AIPW, doubly robust (trimmed) | selection on observables | trimmed ATT, weeks >= 54 | -0.166 | -0.183 to -0.144 | -0.172 | +0.006 |

**Gates:** pre-trend joint test p = 0.646 (11 coefficients), placebo -0.007 (CI -0.020 to 0.008, covers zero),
overlap pass. A linear differential trend of -0.018 per week would be needed to erase the effect, 27x the
estimated pre-trend slope. Warnings: max |SMD| of eligible units 1.99 (large stations adopted first; DiD
differences this out) and poor cross-sectional overlap: trimming at 0.05/0.95 drops 22 of 72 adopters and 10 of 48
controls, control ESS 8.6 (untrimmed IPW -0.186, AIPW -0.179).

**By cohort and size band** (cohort-time DiD; every group decision is `ROLL_OUT`)

| Group | Estimate | 95% CI | Truth | Decision |
|---|---:|---|---:|---|
| Cohort week 30 | -0.206 | -0.234 to -0.179 | -0.193 | ROLL_OUT |
| Cohort week 42 | -0.182 | -0.211 to -0.150 | -0.176 | ROLL_OUT |
| Cohort week 54 | -0.149 | -0.178 to -0.121 | -0.154 | ROLL_OUT |
| Large stations | -0.213 | -0.235 to -0.191 | -0.196 | ROLL_OUT |
| Small stations | -0.116 | -0.142 to -0.090 | -0.128 | ROLL_OUT |

### Hillstrom: do observational estimators recover the experimental answer?

Real file, 64,000 customers: no rows dropped; 28,776 `zip_code` values spelt "Surburban" relabelled. The
confounded subsample keeps 31,961 customers (21,258 e-mailed, 10,703 controls). Propensities lie in 0.09-0.99,
nothing is trimmed at 0.01/0.99, control ESS 3,266, and the largest |SMD| falls from 0.86 to 0.013 after weighting.
Bias = estimate - experimental ATT of the retained e-mailed group; 95% CIs from 200 joint customer bootstraps.

| Outcome | RCT ATE (full sample) | Benchmark ATT | Naive bias | Regression bias | IPW bias | AIPW bias | AIPW cuts naive bias by |
|---|---|---|---|---|---|---|---:|
| Visit (rate) | 0.0609 (0.0554 to 0.0663) | 0.0628 (0.0561 to 0.0697) | +0.0382 (0.0312 to 0.0440) | +0.0060 (-0.0028 to 0.0152) | +0.0090 (0.0007 to 0.0207) | +0.0088 (0.0006 to 0.0203) | 77% |
| Conversion (rate) | 0.0050 (0.0035 to 0.0064) | 0.0053 (0.0035 to 0.0074) | +0.0028 (0.0010 to 0.0044) | +0.0014 (-0.0006 to 0.0034) | +0.0006 (-0.0022 to 0.0033) | +0.0006 (-0.0021 to 0.0032) | 79% |
| Spend ($/customer) | 0.597 (0.376 to 0.817) | 0.647 (0.393 to 0.956) | +0.333 (0.114 to 0.545) | +0.181 (-0.229 to 0.505) | -0.117 (-1.131 to 0.446) | -0.121 (-1.137 to 0.449) | 64% |

Reading: the naive comparison overstates every lift and its bias interval excludes zero. Adjustment removes most
of it. For visit, a residual IPW/AIPW bias of about +0.009 remains and its interval only just excludes zero; the
same design simulated over many replicates shows no systematic IPW/AIPW bias
(`test_weighting_is_unbiased_across_replications`), so this is most likely the noise of one selection draw, but
it is a reminder that "close" is not "exact". For spend (zero-inflated) the weighted estimators are unbiased
in the interval sense but very imprecise.

### Monte Carlo on the simulator (200 replicates, 199 bootstrap draws each, `causal-impact montecarlo --reps 200`)

| Estimator | Bias (MC SE) | RMSE | 95% CI coverage (MC SE) |
|---|---|---:|---|
| Cohort-time DiD | -0.0004 (0.0006) | 0.0081 | 0.940 (0.017) |
| TWFE | +0.0103 (0.0002) | 0.0105 | – |
| Naive difference (station level) | -0.0331 (0.0008) | 0.0347 | – |
| Regression adjustment (CR1) | +0.0002 (0.0003) | 0.0042 | 0.980 (0.010) |
| IPW (trimmed truth) | -0.0000 (0.0008) | 0.0108 | – |
| AIPW (trimmed truth) | +0.0006 (0.0003) | 0.0048 | – |

DiD is unbiased with near-nominal coverage; TWFE is biased towards zero by about 0.010 $/unit because of the
staggered, growing effect; CR1 intervals for the regression are slightly conservative (0.98) with 120 clusters.

These numbers describe this simulator and this one public experiment only.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                   # unit, integration, leakage, edge-case, reference cross-checks
causal-impact demo                       # simulate -> clean -> validate -> estimate -> artifacts/runs/<run_id>/
causal-impact demo --dirty 6             # inject bad records; the cleaning log shows what was removed
causal-impact demo --scenario violated_trend   # the pre-trend gate should block this run
python scripts/download_data.py hillstrom      # -> data/raw/hillstrom.csv (sha256 verified)
causal-impact hillstrom --data data/raw/hillstrom.csv  # RCT benchmark vs observational estimators
causal-impact demo --dirty 6 --hillstrom data/raw/hillstrom.csv --out artifacts/sample_run   # the sample run
causal-impact montecarlo --reps 200      # bias, RMSE and CI coverage against known truth
```

With your own panel (CSV or Parquet, one row per station-week):

```bash
causal-impact validate --data data/my_panel.csv
causal-impact estimate --data data/my_panel.csv --out artifacts/runs
```

Docker:

```bash
docker build -t causal-impact .
docker run --rm -v "$PWD/artifacts:/app/artifacts" causal-impact                 # demo run
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" \
  --entrypoint uvicorn causal-impact app.api:app --host 0.0.0.0 --port 8000       # read-only API
```

## Pipeline

```
raw panel -> cleaning (5 counted rules) -> data contract
          -> panel estimators:   naive pre/post | TWFE (CR1) | cohort-time DiD + cluster bootstrap
          -> station dataset (pre-period covariates, post-window outcome)
          -> station estimators: naive | OLS (CR1) | propensity (IRLS) -> IPW | AIPW (+ bootstrap)
          -> diagnostics (pre-trends, placebo, balance, overlap, sensitivity, segments, cohorts)
          -> decision gates -> artifacts/runs/<run_id>/{results.json, report.html, report.md, *.png, *.csv}
Hillstrom CSV -> cleaning -> RCT benchmark -> confounded subsample -> naive | OLS | IPW | AIPW -> bias + CIs
```

`run_id` is a hash of the input data (and the Hillstrom file, if used), the full config and the package
version, so the same inputs always produce the same ID and any change produces a new one.

## Decision gates

| Gate | Fails when |
|---|---|
| Pre-trend | Joint bootstrap Wald test on pre-period event-study coefficients rejects at `pretrend_p_min`. |
| Placebo | A fake adoption date moved into the pre-period gives an interval that excludes zero. |
| Overlap | Any (cohort, week) cell lacks the minimum number of controls under the never-treated design. |

If a gate fails the result is `HOLD_DESIGN_FAILED`, whatever the point estimate says. Otherwise the result is
`ROLL_OUT` (interval excludes zero in the favourable direction and clears `min_practical_effect`),
`DO_NOT_ROLL_OUT` or `INCONCLUSIVE`. The same rule is applied per cohort and per size segment.
Propensity trimming, low effective sample size and covariate imbalance are reported as warnings.

## Data cleaning rules

| Rule | Definition | Action |
|---|---|---|
| `out_of_range_week` | week missing, non-integer or outside `[min_week, max_week]` | drop |
| `duplicate_station_week` | repeated (station, week) key | keep the first record, drop the rest |
| `missing_outcome` | outcome is null | drop (the cell cannot contribute) |
| `nonpositive_eligible_units` | eligible units missing, 0 or negative | drop (cost per unit undefined) |
| `impossible_labor_hours` | hours < 0, hours/unit > `max_hours_per_unit` (0.10 = 6 min/unit), or within-station robust z of log(hours/unit) > `hours_mad_z` (8), z = (x - median) / (1.4826 MAD) | drop |

Each rule is tested by injecting exactly N bad records (`simulation.dirty_records`) and checking that exactly
N are removed and nothing else (`tests/test_cleaning.py`).

## Repository layout

```
configs/        default.yaml: data, cleaning, estimation, cross_section, sensitivity, decision, hillstrom, simulation
src/            causal_impact: simulate, cleaning, contracts, estimators, crosssection, diagnostics,
                sensitivity, decision, hillstrom, report, io, pipeline, montecarlo, cli
tests/          cleaning rules, exact 2x2 DiD, CR1 vs hand sandwich, IRLS recovery, doubly-robust AIPW,
                known-truth recovery, leakage, null effect, violated trends, Hillstrom recovery, CLI, API
tests/fixtures/ hillstrom_sample.csv: 900 synthetic rows with the Hillstrom schema
scripts/        download_data.py (official URL + sha256), make_fixtures.py
reports/        scientific_memo.md, business_memo.md
docs/           design_memo.md (original DiD design)
app/            read-only FastAPI service over finished runs
artifacts/      sample_run/<run_id>/ committed example outputs
RUNBOOK.md      scheduling, monitoring signals and thresholds, failure modes, rollback, release checklist
```

## Limitations

* Parallel trends and conditional ignorability are assumptions. The pre-trend test can miss a violation that
  starts at adoption; ignorability cannot be tested at all.
* The simulator has a known data-generating process. Real operations have interference between stations,
  anticipation and concurrent changes that are not modelled.
* Trend sensitivity covers linear differential trends only; the continuous-outcome E-value is an approximation.
* Trimming changes the IPW/AIPW estimand to the trimmed ATT (scored against the trimmed truth).
* In the Hillstrom check we design the selection, so the propensity model is correct by construction.
* Segment and cohort estimates use the same gates as the overall decision but are smaller samples.
* Reference cross-checks against scikit-learn and statsmodels run in CI only (`pytest.importorskip`).

## References

Callaway & Sant'Anna (2021), *Difference-in-Differences with Multiple Time Periods*
([arXiv:1803.09015](https://arxiv.org/abs/1803.09015)); Goodman-Bacon (2021); *Difference-in-Differences
Designs: A Practitioner's Guide* ([arXiv:2503.13323](https://arxiv.org/abs/2503.13323)); Hernan & Robins,
[*Causal Inference: What If*](https://miguelhernan.org/whatifbook); VanderWeele & Ding (2017), E-values;
LaLonde (1986); Hillstrom (2008),
[MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html).

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
