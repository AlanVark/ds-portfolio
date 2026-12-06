# Validation `fcf80a23927d`

## Type I error

| Test | Scenario | Reps | Rate | MC SE | Kind | Holds alpha |
|---|---|---|---|---|---|---|
| welch_t | normal, n=(n/2, n), SD ratio 2 (smaller arm noisier) | 2000 | 4.80% | 0.48 pp | valid | yes |
| student_t | same data: pooled variance (wrong model) | 2000 | 10.60% | 0.69 pp | naive | NO |
| welch_t | lognormal (heavy right tail) | 2000 | 4.95% | 0.49 pp | valid | yes |
| two_proportion_z | p = 0.10 | 2000 | 4.95% | 0.49 pp | valid | yes |
| fisher_exact | n = 40 per arm, p = 0.05 (sparse cells) | 2000 | 0.45% | 0.15 pp | valid | yes |
| chi2_independence | 3 arms x binary, p = 0.2 | 2000 | 4.50% | 0.46 pp | valid | yes |
| mann_whitney_u | normal | 2000 | 5.60% | 0.51 pp | valid | yes |
| paired_t | pre/post, rho = 0.6 | 2000 | 5.00% | 0.49 pp | valid | yes |
| mcnemar | paired binary, p = 0.3 | 2000 | 4.05% | 0.44 pp | valid | yes |
| poisson_exact | Poisson counts, varying exposure | 2000 | 4.70% | 0.47 pp | valid | yes |
| poisson_exact (naive) | overdispersed counts (NB, k = 1), Poisson SE | 2000 | 27.30% | 1.00 pp | naive | NO |
| quasi_poisson | overdispersed counts (NB, k = 1), dispersion-corrected | 2000 | 5.40% | 0.51 pp | valid | yes |
| delta_ratio | clicks/views per user (user-randomized) | 2000 | 4.95% | 0.49 pp | valid | yes |
| naive per-event z | same data treating views as independent | 2000 | 8.00% | 0.61 pp | naive | NO |
| ols_hc1 | heteroskedastic errors with a covariate | 2000 | 5.65% | 0.52 pp | valid | yes |
| welch_t (naive) | cluster-randomized, 40 clusters x 25, ICC 0.05 | 2000 | 19.25% | 0.88 pp | naive | NO |
| ols_cr1 | same data, cluster-robust SEs | 2000 | 5.10% | 0.49 pp | valid | yes |
| cluster_means_welch | same data, cluster means | 2000 | 5.00% | 0.49 pp | valid | yes |
| cuped_welch | pre-period covariate rho = 0.7 | 2000 | 5.50% | 0.51 pp | valid | yes |
| permutation | lognormal, 500 permutations | 300 | 5.00% | 1.26 pp | valid | yes |

## Power

| Metric | n/arm | Analytic | Simulated | MC SE |
|---|---|---|---|---|
| continuous | 50 | 24.0% | 22.2% | 1.3 pp |
| continuous | 100 | 42.4% | 39.9% | 1.5 pp |
| continuous | 200 | 70.5% | 68.7% | 1.5 pp |
| continuous | 400 | 94.2% | 94.4% | 0.7 pp |
| binary | 250 | 18.3% | 19.2% | 1.2 pp |
| binary | 500 | 31.8% | 32.0% | 1.5 pp |
| binary | 1000 | 55.7% | 57.2% | 1.6 pp |
| binary | 2000 | 84.5% | 86.6% | 1.1 pp |

## Peeking

| Looks | Naive | Fixed | OBF |
|---|---|---|---|
| 1 | 5.40% | 5.40% | 5.40% |
| 2 | 8.86% | 5.60% | 5.61% |
| 5 | 15.15% | 5.33% | 5.50% |
| 10 | 19.70% | 4.69% | 4.69% |
| 20 | 25.03% | 5.10% | 5.19% |

CUPED: theory 49.0%, measured 52.1%.

![Type I](type1.png)

![Power](power.png)

![Peeking](peeking.png)
