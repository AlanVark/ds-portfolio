# Scientific memo: does the station scheduling policy cut cost per unit, and where should it roll out?

Companion documents: [design memo](../docs/design_memo.md) (original DiD design),
[business memo](business_memo.md), [README](../README.md), sample report
(`artifacts/sample_run/<run_id>/report.html`, the ID is in `artifacts/sample_run/LATEST`).

> Station data is synthetic, with a known true effect. The real-data check uses the public Hillstrom
> e-mail experiment. No number here is a realised saving.

All measured values below come from `artifacts/sample_run/40df442fb660/results.json` (package 0.2.0, demo with
6 injected bad records per cleaning rule and the real Hillstrom file) and `artifacts/monte_carlo/mc_200.json`.

## 1. Decision and estimands

**Decision.** Roll the scheduling policy out to more stations, to some cohorts or segments only, or not at all.
The analysis informs a person; it never triggers a rollout.

| Estimand | Definition | Estimators |
|---|---|---|
| ATT (DiD) | mean of Y(1) - Y(0) for adopting stations over all their post-adoption weeks, cohort-size weighted | naive pre/post, TWFE, cohort-time DiD |
| ATT(g), ATT(segment) | the same, by adoption cohort g and by station size band | cohort-time DiD |
| ATT (cross-section) | mean of Y(1) - Y(0) for adopters over the common post window (weeks >= last adoption week) | naive difference, regression adjustment, IPW, AIPW |
| ATT (cross-section, trimmed) | the same for adopters whose propensity lies inside the trimming bounds | IPW, AIPW |

The DiD and cross-sectional ATTs average over different weeks (all post weeks vs the common window, where
effects have had longer to grow), so each estimator is scored against the truth of its own estimand.

## 2. Causal structure (DAG)

```mermaid
flowchart LR
  Size[Station size<br/>observed via eligible units] -->|early adoption| D[Policy adoption D]
  Size -->|lower baseline cost| Y[Cost per unit Y]
  Size -->|bigger effect| Y
  Pre[Pre-period cost and labour hours] --> D
  Base[Unobserved station baseline alpha] --> Pre
  Base --> Y
  Season[Season and peak] --> Y
  Trend[Network-wide trend] --> Y
  Region[Regional weekly shocks] --> Y
  D -->|effect grows with exposure| Y
  U[Unmeasured trend shifter<br/>violated_trend scenario only] -.-> D
  U -.-> Y
```

Size and the station baseline drive both adoption and cost. Season and trend affect everyone and bias any
before/after comparison. `U` exists only in the `violated_trend` scenario; it is what the pre-trend gate and
the sensitivity analysis are for.

## 3. Identification assumptions by estimator

| Estimator | Identifies the ATT if... | How it is checked here |
|---|---|---|
| Naive pre/post (adopters only) | nothing else changes cost between the two periods | fails by design (trend + peak season) |
| TWFE, CR1 by station | parallel trends **and** a homogeneous, static effect | biased with staggered, growing effects (Goodman-Bacon); shown in tests and Monte Carlo |
| Cohort-time DiD (primary) | parallel trends from week g-1, no anticipation, no interference, stable cohorts | joint pre-trend test, placebo adoption date, event study, linear-trend breakdown slope |
| Naive difference in means | adoption is as good as random | fails by design (size selects adoption) |
| Regression adjustment (OLS, CR1) | conditional ignorability given pre-period covariates **and** a linear control-outcome model | balance table; agreement with AIPW |
| IPW (Hajek) | conditional ignorability, correct propensity model, overlap | propensity histograms, trimming counts, ESS, weighted balance |
| AIPW (doubly robust) | conditional ignorability, overlap, and either the propensity or the outcome model correct | DR unit test (each model wrong in turn); Hillstrom recovery |

Covariates are pre-period means taken before the *first* adoption in the panel, so none can be affected by
treatment (`test_station_features_use_pre_period_only`). Standard errors: DiD uses a station-level cluster
bootstrap stratified by cohort; TWFE and the regression use CR1 cluster-robust SEs by station (checked against a
hand-computed sandwich and, in CI, statsmodels); IPW/AIPW use a stratified station bootstrap that refits the
propensity model in every draw.

## 4. Results (sample run)

Cleaning removed 30 of 9,372 rows (exactly 6 per rule); the contract passed with 18 missing station-weeks.

| Estimator | Estimand | Estimate | 95% CI | Truth | Error |
|---|---|---:|---|---:|---:|
| Naive pre/post | ATT, all post weeks | -0.220 | – | -0.179 | -0.041 |
| TWFE (CR1) | ATT, all post weeks | -0.167 | -0.175 to -0.159 | -0.179 | +0.012 |
| **Cohort-time DiD** | ATT, all post weeks | **-0.185** | **-0.202 to -0.169** | -0.179 | -0.006 |
| Naive difference | ATT, weeks >= 54 | -0.221 | -0.243 to -0.200 | -0.183 | -0.038 |
| Regression (OLS, CR1) | ATT, weeks >= 54 | -0.182 | -0.194 to -0.171 | -0.183 | +0.001 |
| IPW (trimmed) | trimmed ATT, weeks >= 54 | -0.163 | -0.188 to -0.142 | -0.172 | +0.009 |
| AIPW (trimmed) | trimmed ATT, weeks >= 54 | -0.166 | -0.183 to -0.144 | -0.172 | +0.006 |

Gates: pre-trend p = 0.646 (pass), placebo -0.007 (-0.020 to 0.008, covers zero, pass), overlap pass. Max
|SMD| 1.99 on eligible units (warning; expected, since large stations adopt first). Cross-sectional overlap is
weak: trimming at 0.05/0.95 removes 22 of 72 adopters and 10 of 48 controls and the weighted controls have an
ESS of 8.6, which is why the trimmed IPW/AIPW target a different (trimmed) truth and have wider intervals.
Untrimmed, IPW gives -0.186 and AIPW -0.179.

Monte Carlo (200 replicates): DiD bias -0.0004 (MC SE 0.0006), RMSE 0.0081, CI coverage 0.940 (0.017); TWFE bias
+0.0103 (0.0002); naive station-level bias -0.0331 (0.0008); regression bias +0.0002 (0.0003) with CR1 coverage
0.980 (0.010); IPW bias -0.0000 (0.0008), RMSE 0.0108; AIPW bias +0.0006 (0.0003), RMSE 0.0048.

## 5. Does the method recover an experimental answer? (Hillstrom)

Design: 64,000 customers were randomized to e-mail (mens or womens) or no e-mail. The RCT gives the benchmark.
We then keep engaged e-mailed customers and lapsed controls with probabilities `sigmoid(+/- s(X))`,
`s(X) = 0.8 z(log1p history) - 0.8 z(recency) - 0.5 newbie + 0.5 multichannel` (fixed seed). Because
`logit P(D=1 | X, kept) = log 2 + s(X)` is linear in the features, the logistic propensity model is correctly
specified by construction; the linear outcome model is not (binary and zero-inflated outcomes). The target is
the experimental ATT for the retained e-mailed population (full RCT, weighted by the known retention
probability). One customer bootstrap gives intervals for every estimate *and* for its bias.

Data: 64,000 rows, none dropped, 28,776 "Surburban" labels fixed. Kept 31,961 (21,258 e-mailed, 10,703 controls);
propensities 0.09-0.99, nothing trimmed, control ESS 3,266, max |SMD| 0.86 before and 0.013 after weighting.

| Outcome | RCT ATE | Benchmark ATT | Naive bias | Regression bias | IPW bias | AIPW bias |
|---|---|---|---|---|---|---|
| Visit | 0.0609 (0.0554, 0.0663) | 0.0628 (0.0561, 0.0697) | +0.0382 (0.0312, 0.0440) | +0.0060 (-0.0028, 0.0152) | +0.0090 (0.0007, 0.0207) | +0.0088 (0.0006, 0.0203) |
| Conversion | 0.0050 (0.0035, 0.0064) | 0.0053 (0.0035, 0.0074) | +0.0028 (0.0010, 0.0044) | +0.0014 (-0.0006, 0.0034) | +0.0006 (-0.0022, 0.0033) | +0.0006 (-0.0021, 0.0032) |
| Spend ($) | 0.597 (0.376, 0.817) | 0.647 (0.393, 0.956) | +0.333 (0.114, 0.545) | +0.181 (-0.229, 0.505) | -0.117 (-1.131, 0.446) | -0.121 (-1.137, 0.449) |

AIPW reduces the absolute naive bias by 77% (visit), 79% (conversion) and 64% (spend). The naive bias interval
excludes zero for every outcome. For visit the IPW/AIPW bias interval only just excludes zero (+0.009); because the
propensity model is correct by construction and the same design shows no systematic bias across simulated
replicates (`test_weighting_is_unbiased_across_replications`), we attribute it to the noise of the single fixed
selection draw (the interval is a 95% interval, so a 2-SE miss in one of three outcomes is not surprising). For
spend, weighting is nearly unbiased but imprecise (bias interval about 1.6 $ wide).

## 6. Sensitivity

* **Trend sensitivity (DiD).** A line through the pre-period event-study coefficients is extrapolated and removed
  from the post-period ones; the breakdown slope is the differential trend that would erase the average effect.
* **Unmeasured confounding (cross-section).** E-value (VanderWeele & Ding 2017) via `RR = exp(0.91 d)` with
  `d = AIPW / SD(Y | control)`, for the point estimate and for the CI limit nearest zero. A binary omitted
  confounder with outcome effect gamma and prevalence gap delta biases the estimate by gamma x delta; the grid
  shows the AIPW estimate after removing the worst-case bias, and the breakdown product is benchmarked against
  the shift produced by all observed covariates (|naive - AIPW|).

Measured: the pre-period slope is +0.0007 per week; a differential trend of -0.018 per week (27x larger) would be
needed to erase the average post effect, and removing the extrapolated pre-trend moves the average post effect
from -0.165 to -0.171. For the station-level AIPW, d = -3.22 control SDs, E-value 37.0 for the point estimate
and 25.1 for the CI limit nearest zero. In the omitted-confounder grid no combination (gamma up to 0.10,
delta up to 0.5) explains the effect away; the breakdown product gamma x delta = 0.166 is 3.0x the shift
produced by all observed covariates (0.055). The E-value is large because the simulated effect is large relative
to station-level noise; it says nothing about real operations.

## 7. Which estimate is trusted, and why

The **cohort-time DiD** is the decision estimate. It removes all time-invariant station differences (observed
or not) through the base-week difference, does not use already-treated stations as controls, and comes with a
testable implication (flat pre-trends) and a placebo. The cross-sectional estimators rely on conditional
ignorability given three pre-period summaries, which cannot be tested; they are reported as a robustness check
on a different estimand, and the Hillstrom exercise shows how well that class of estimator recovers an
experimental answer when ignorability holds by construction. Agreement between DiD and AIPW raises confidence;
disagreement would point to time-varying confounding and would hold the decision.

## 8. Rollout recommendation by cohort and segment

Overall: `ROLL_OUT` (no failed gates). DiD (-0.185) and untrimmed AIPW (-0.179) agree within their intervals.

| Group | Estimate | 95% CI | Truth | Decision |
|---|---:|---|---:|---|
| Cohort 30 | -0.206 | -0.234 to -0.179 | -0.193 | ROLL_OUT |
| Cohort 42 | -0.182 | -0.211 to -0.150 | -0.176 | ROLL_OUT |
| Cohort 54 | -0.149 | -0.178 to -0.121 | -0.154 | ROLL_OUT |
| Large | -0.213 | -0.235 to -0.191 | -0.196 | ROLL_OUT |
| Small | -0.116 | -0.142 to -0.090 | -0.128 | ROLL_OUT |

The later cohorts show smaller averages because they have had fewer post weeks for the growing effect to build;
small stations benefit about half as much as large ones. 38 of the 48 stations that have not adopted are small,
so the expected gain from the next wave is closer to the small-station estimate than to the overall ATT.

## 9. Limitations

* Parallel trends and conditional ignorability are assumptions. The pre-trend test has limited power against
  violations that start at adoption.
* No interference is assumed; shared labour pools or rerouted volume between stations would violate it.
* The trend sensitivity covers linear differential trends only; the E-value conversion for continuous outcomes
  is an approximation.
* Propensity trimming changes the estimand to the trimmed ATT; the truth used for scoring is trimmed the same way.
* The Hillstrom selection is designed by us, so the propensity model is correct by construction; real
  observational data would rarely be this kind.
* The simulator has a known data-generating process; real operations have anticipation, concurrent launches
  and measurement changes that are not modelled.

## References

Callaway & Sant'Anna (2021); Goodman-Bacon (2021); Hernan & Robins, *Causal Inference: What If*; Hirano, Imbens &
Ridder (2003); Robins, Rotnitzky & Zhao (1994); Sant'Anna & Zhao (2020); VanderWeele & Ding (2017);
LaLonde (1986); Hillstrom (2008), MineThatData E-Mail Analytics and Data Mining Challenge.
