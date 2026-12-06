# Business memo - staffing to the cost-optimal demand quantile

**To:** Operations planning leads **From:** Alan Varkey **Re:** daily staffing from probabilistic forecasts

## Decision

Should daily labour plans be set from a point forecast (or last week's volume), or from the demand quantile
implied by what a short hour costs compared with an idle hour?

## Recommendation

<!-- MEMO:START -->
**Recommendation:** staff each node-day to the demand quantile implied by the cost ratio, here P75, taken from
the released calibrated forecast. Do not staff to last week's volume or to a median forecast. Pilot this as a
recommendation next to the current plan before any change to how plans are made. All figures come from sample
run `941c4464c205` on synthetic data, with illustrative costs.

* **Released model:** seasonal AR / dynamic regression (`dynreg-3ca487931c7e`). It passed the release gate,
  improving on seasonal naive by 21.0% on store-level MASE and 22.6% on scaled pinball.
* **Simulated cost per store-day** over 700 backtest store-days:
  * Seasonal-naive point staffing: 117.9.
  * Champion P50 (median) staffing: 91.0, a difference of -26.9 (95% CI -36.2 to -17.8).
  * Champion P75 staffing: 76.8, a difference of -41.1 (95% CI -52.1 to -29.8).
* **Where the gain comes from:**
  * Seasonal naive moved to its own P75 costs 96.7, a difference of -21.2 (95% CI -28.7 to -14.2). So both the
    better forecast and the cost-aware quantile contribute.
  * The empirical cost curve is flat between P65 and P75 (minimum on the grid at P70: 76.4). The exact rate
    ratio matters less than using a calibrated quantile at all.
* **Where it does not work:**
  * On calendar peak days the P10-P90 band covers only 71.4% of store-days, against 80% nominal. Holiday and
    pre-Christmas plans need an extra buffer or a flex pool.
  * The planted unexpected peak was missed badly: WAPE 53.8% on those 5 days. The service detects such days
    afterwards and protects the next training window. It cannot see them coming.
* **New node:** the cold-start store (WI_2, 18 days of history) is better served by the hierarchy-share rule,
  with a WAPE of 23.6%, than by forecasting from its own history: 28.4% for seasonal naive and 32.4% for ETS.

These are **simulated** costs on synthetic backtest actuals. They show how the decision rule behaves; they are
not realised savings and say nothing yet about accuracy on a real network.
<!-- MEMO:END -->

## How to read the numbers

* All data is synthetic. Costs use illustrative rates from the config (75 per short hour, 25 per idle hour,
  10 units per labour hour). Cost differences are **simulated** on backtest actuals, not realised impact.
* The critical ratio c_u / (c_u + c_o) = 0.75 means: staff so that demand is covered on about three days out
  of four. If finance revises the rates, the quantile moves; the cost curve in the report shows how much is
  lost if the ratio is wrong.

## Risks

* Under-forecast at a node means people under pressure, not only cost. Per-node bias must be reviewed weekly.
* An unexpected peak (no calendar signal) will still be under-staffed; the plan needs a flex pool and the
  escalation playbook in RUNBOOK.md.
* New nodes run on a hierarchy-share rule for their first weeks and need a wider buffer.

## Next steps

1. Run the same pipeline on real M5 (one store first) and compare gate results with the synthetic run.
2. Agree cost rates with finance and operations; record them in config with an owner.
3. Pilot as a recommendation next to the current plan for four weeks; compare realised overtime and idle hours.
4. Add shift-level granularity (intraday profile) once daily accuracy is accepted.
