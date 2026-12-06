# Experiment readout - run `68e77b91155f`

## What this means

- No sample ratio mismatch (chi-square p = 0.90); arm sizes match the planned allocation.
- Mens E-Mail changed visit by +7.66 pp (95% CI +7.00 pp to +8.32 pp; holm-adjusted p = 3.4e-111).
- Womens E-Mail changed visit by +4.52 pp (95% CI +3.89 pp to +5.16 pp; holm-adjusted p = 1.6e-43).
- Mens E-Mail changed conversion by +0.68 pp (95% CI +0.50 pp to +0.86 pp; holm-adjusted p = 6.1e-13).
- Womens E-Mail changed conversion by +0.31 pp (95% CI +0.15 pp to +0.47 pp; holm-adjusted p = 0.00031).
- Mens E-Mail changed spend by +0.770 (95% CI +0.485 to +1.055; holm-adjusted p = 3.5e-07).
- Womens E-Mail changed spend by +0.424 (95% CI +0.169 to +0.680; holm-adjusted p = 0.0011).
- CUPED with the pre-period covariate 'history' cut variance by 0.0% to 0.4% across arm x metric pairs; the largest shift in a point estimate was 0.05 unadjusted standard errors (randomization balanced the covariate, so adjustment changes precision, not the estimand).
- Segment heterogeneity: 3 of 4 interaction tests have p < 0.05 (exploratory, unadjusted across this family).

## Cleaning log

| Rule | Rows | Action |
|---|---|---|
| input rows | 64,000 | - |
| arm label whitespace | 0 | fixed |
| arm missing or not in config | 0 | dropped |
| missing or non-numeric outcome | 0 | dropped |
| visit not in {0, 1} | 0 | dropped |
| conversion not in {0, 1} | 0 | dropped |
| spend negative | 0 | dropped |
| conversion without visit | 0 | dropped |
| spend > 0 without conversion | 0 | dropped |
| conversion with zero spend | 0 | flagged |
| history missing or negative | 0 | dropped |
| identical rows | 6,562 | kept |
| purchase_history derived from mens/womens | 64,000 | derived |
| output rows | 64,000 | - |

## SRM: chi2 = 0.220, p = 0.8957

## Effects (holm)

| Arm | Metric | Effect | 95% CI | p | p (holm) |
|---|---|---|---|---|---|
| Mens E-Mail | visit | +7.66 pp | [+7.00 pp, +8.32 pp] | <0.0001 | <0.0001 |
| Womens E-Mail | visit | +4.52 pp | [+3.89 pp, +5.16 pp] | <0.0001 | <0.0001 |
| Mens E-Mail | conversion | +0.68 pp | [+0.50 pp, +0.86 pp] | <0.0001 | <0.0001 |
| Womens E-Mail | conversion | +0.31 pp | [+0.15 pp, +0.47 pp] | 0.0002 | 0.0003 |
| Mens E-Mail | spend | +0.7698 | [+0.4851, +1.0545] | <0.0001 | <0.0001 |
| Womens E-Mail | spend | +0.4244 | [+0.1690, +0.6799] | 0.0011 | 0.0011 |

![Effects](effects.png)

## Warnings

- guardrail 'unsubscribe' is in the plan but not recorded in the data: it cannot be assessed, so a ship decision must not assume it is safe
