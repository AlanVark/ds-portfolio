# Business memo: which devices to inspect first

**To:** maintenance planning · **From:** Alan Varkey · **Status:** recommendation, based on synthetic and
simulated data only

## Decision
How should a fixed inspection budget be spent, and how far ahead can engine maintenance be planned?

## Recommendation
1. **When capacity is fixed, rank by the calibrated risk model.** In the AI4I test period (2,000
   processes, 39 failures), the top 40 by model risk held 25 failures (precision 0.625), against 13 for
   the current-style rules (0.325). The paired difference is +0.30 [+0.12, +0.48].
2. **Keep the two rules (tool wear > 200 min, power outside 3.5–9 kW) as a guard-rail, not as the
   queue.** Without a capacity limit, the rules flag 134 processes and miss 3 failures. At the
   illustrative 20:1 cost ratio, that is cheaper than the model's threshold (48,500 vs 66,750
   illustrative units). It works because the test period had no heat-dissipation failures; the rules
   would miss those entirely.
3. **Plan engine work from predicted RUL with an alert at RUL ≤ 30 cycles.** On 20 held-out simulated
   engines, every failure got at least 10 cycles of warning (median 29.5), with no early false alarms.
   Official test RMSE was 16.3 cycles, against 36.8 for planning by average life.
4. **Size the budget as its own decision.** In the simulated fleet, failures arrive at 8.5 per step
   against 3 inspections per step. Even a perfect ranker would leave most alerts waiting.

## What the numbers mean (and do not mean)
* The cost figures are **illustrative configuration values** (missed failure = 5,000, inspection =
  250), applied to synthetic data. They are **not savings**, realised or forecast.
* The data are synthetic (AI4I) or simulated (C-MAPSS, telemetry). Real equipment will be noisier.
  Expect lower precision, and validate in shadow mode first.

## Risks
* **Failure mix shifts.** The rules look good only because heat-dissipation failures were absent. Track
  per-mode recall.
* **Train/serve skew.** The canary in the sample run (feature order rotated) produced ECE 0.664 and was
  rolled back automatically. Keep the canary step in every release.
* **Input drift.** A torque shift (PSI 0.35) was detected. Calibration held this time, but that will not
  always be so: review, then retrain.

## Next steps
1. Run in shadow mode on real work orders for one quarter, and compare queue precision against the
   current practice.
2. Get a real cost ratio from finance and re-choose the threshold.
3. Add asset-level grouping to the splits, and per-segment budgets if H-type assets matter.
