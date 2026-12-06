# Technical design: experimentation toolkit

## Problem framing

Analysts in operations and marketing run A/B tests that fail in a small number of recurring ways: the unit of
analysis is finer than the unit of randomization (orders analysed independently when stores were randomized),
dashboards are checked daily and the test is stopped at the first p < 0.05, a paired test is run on independent
samples, a z-test is applied to a 2x2 table with three successes, several arms and metrics are read without a
multiplicity correction, and heavy-tailed revenue is summarised by a single t-test. Each of these produces
confident-looking numbers that are wrong.

**Decision supported:** before launch, *how should this experiment be designed and analysed* (sample size,
runtime, test, stopping rule, family-wise error control); after it ends, *what did it show, with what
uncertainty, and is the data healthy enough to believe it*.

The toolkit therefore has three layers:

1. **Statistical methods reference** (`distributions`, `stattests`, `design`, `sequential`): every test returns
   the same typed `StatResult` with estimate, CI, p-value, the assumptions it checked and the warnings they
   raised.
2. **Design guard rails** (`config`, `selector`, `planning`): a strict pydantic experiment config is turned into
   a preregistration document; the selector refuses invalid analysis plans instead of silently running them.
3. **Evidence** (`simulate`, `validation`): Monte Carlo proof that each test holds its nominal level, has the
   power its formula claims, and that the naive alternatives fail.

## Assumptions

* Randomization is the identification strategy: the estimand is the intention-to-treat average effect of
  *assignment*. No causal claim beyond the randomized contrast is made.
* SUTVA: one unit's assignment does not affect another's outcome, except within declared clusters.
* Covariates used for CUPED / regression adjustment are measured before randomization. The config refuses
  a covariate that is also an outcome or is declared post-treatment.
* Missing outcomes are handled complete-case; this is unbiased only under MCAR, which is why the contract
  warns on differential missingness and the validation suite measures MNAR bias.
* The real-data example (Hillstrom 2008) is a randomized marketing experiment with a two-week outcome window.

## Method choices and alternatives rejected

| Choice | Why | Alternatives rejected |
|---|---|---|
| Implement distributions from first principles | No scipy in the target sandbox, and it demonstrates the numerics (continued fractions, tail accuracy). scipy is still used in CI as a cross-check. | Hard-coded critical-value tables (no arbitrary df); normal approximations everywhere (wrong for small n). |
| Welch as the default mean test | Calibrated with unequal variances and unequal arms; costs nothing when variances are equal. | Student t by default (over-rejects when the smaller arm is noisier, shown in validation). |
| Pooled SE for the proportion z-test, unpooled for the CI | Pooled SE is exact under H₀ (same p); the CI must not assume H₀. | Wald test with unpooled SE (slightly anti-conservative at small n). |
| Fisher / Agresti-Caffo when expected cells < 5 | Exact under fixed margins; Agresti-Caffo keeps near-nominal CI coverage at tiny n. | Yates-corrected chi-square (over-conservative, still approximate). |
| CR1 cluster-robust SEs with t(G-1) | Standard, matches statsmodels' default; simple to explain. Cluster-means Welch as a robustness check. | Mixed models (need distributional assumptions and an optimizer); wild cluster bootstrap (better at G < 30 but heavier; documented as the next step). |
| Delta method for ratio metrics | Correct variance when the denominator varies per randomization unit; closed form. | Per-event binomial SE (treats views as independent, over-rejects); bootstrap (fine but slow at scale). |
| Quasi-Poisson fallback | Overdispersion is the norm for counts; one-parameter fix with an explicit dispersion check. | Plain Poisson (over-rejects badly when φ > 1); negative binomial MLE (needs an optimizer). |
| CUPED θ on the pooled, arm-blind sample | Keeps the estimator unbiased; equivalent to OLS with a centred covariate (shown side by side). | Per-arm θ (adds a small bias/variance trade-off); using post-period covariates (biased). |
| Lan-DeMets OBF spending with exact recursion | Spends little alpha early, so the final look is almost a fixed-horizon test; allows unplanned look timing. | Haybittle-Peto 3.0 bounds (simple but not exact); always-valid / mSPRT methods (different estimand, harder to communicate). |
| Holm for the confirmatory family, BH for exploratory segments | Holm controls FWER and is uniformly better than Bonferroni; BH controls FDR where discovery, not proof, is the goal. | No correction (FWER ~ 1 - (1-α)^m); Bonferroni (needlessly conservative). |
| Heavy tails: Welch on the mean + bootstrap + capped mean, trimmed mean only if non-degenerate | The business estimand is the mean; robustness checks show whether a few customers drive it. | Mann-Whitney as the primary spend test (tests a different estimand; with 99% zeros it mostly tests conversion). |

## Selector rules (refuse / warn)

| Condition | Action |
|---|---|
| randomization unit ≠ analysis unit and the planned test is not cluster-robust | **refuse**, recommend `ols_cr1` (or `delta_ratio` for ratio metrics) |
| paired test planned on an unpaired design, or pair ids do not match | **refuse** |
| `continuous_monitoring` stopping rule | **refuse**, recommend group-sequential alpha spending |
| test cannot handle the metric type | **refuse**, recommend the default for that type |
| planned two-proportion z / chi-square with expected cell < 5 | warn, switch to Fisher exact |
| Student t with unbalanced allocation or variance ratio > 2 | warn, switch to Welch |
| clustered with < 30 clusters, or no ICC | warn |
| Mann-Whitney with an absolute-mean estimand | warn (different estimand) |
| heavy-tailed metric | warn, add bootstrap / capped / trimmed robustness checks |
| several arms x metrics | add the configured multiplicity adjustment |

## Data flow

```
YAML config ──► pydantic Config (extra="forbid", cross-field validators)
   │                 │
   │ plan            ├─ selector ─► recommendation / refusal (exit 3)
   ▼                 ▼
preregistration.md   analyze: raw CSV ─► clean_experiment (logged rules) ─► contract (exit 2 on failure)
                                    ─► SRM ─► per arm x metric selected test ─► Holm / BH
                                    ─► CUPED + OLS-HC1 check ─► heavy-tail robustness ─► segments + interaction
                                    ─► artifacts/runs/<run_id>/ (immutable; LATEST pointer)
simulate: ValidationConfig ─► Monte Carlo blocks (seeded) ─► artifacts/validation/<validation_id>/
```

`run_id = sha256(data fingerprint + config + package version)[:12]`; an existing run folder is never rewritten.

## Testing strategy

* Distribution functions against published table values and closed forms; scipy grid cross-check in CI.
* Every test against hand-computed values or identities (z² = χ², CR1(singletons) = HC1, classical OLS =
  Student t, delta method with constant denominator = Welch).
* Edge cases: sparse cells, zero events, missing outcomes, unaligned pairs, degenerate trimmed means,
  rank-deficient designs, treatment varying within clusters.
* Selector refusals and warnings; config validators.
* End to end on synthetic Hillstrom-schema data with known lifts (recovery, null results reported, SRM detected,
  immutability, determinism); CLI exit codes.
* Monte Carlo: naive cluster analysis and naive Poisson over-reject; CR1, cluster means and quasi-Poisson hold
  alpha; CUPED reduction tracks ρ²; MNAR missingness biases the complete-case estimate.

## Known limitations

* CR1 with t(G-1) can still over-reject with very few clusters; a wild cluster bootstrap is not implemented.
* No Wilcoxon signed-rank (paired ordinal outcomes fall back to paired t with a warning).
* Group-sequential support covers efficacy boundaries only (no futility bounds) and assumes equal increments in
  the simulation used for max-sample inflation.
* The heterogeneity analysis is exploratory; it is not a substitute for a pre-registered subgroup test.
