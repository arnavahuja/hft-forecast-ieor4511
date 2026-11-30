# Pre specified cost aware trading protocol

The original protocol was recorded on 2026-11-13 before cost experiment results were
generated. This English version translates that protocol for repository publication;
it does not claim a new preregistration date or an independent post-publication test.

## Data and forecasts

Use the already audited 47-stock 2024H1 one-minute NBBO data without changing the raw
cache or requesting new WRDS data. Original run predictions are unavailable. Reproduce
the independent Ridge return head of `logit_ridge` under `config_taq_lag1.yaml`, with
alpha=1, the original purged walk-forward folds, 40 historical training sessions,
training-only StandardScaler and uniqueness weights. The classification head does not
affect the return head and is not fitted. No hyperparameter search is performed.

Use original `usable_rows` for training. Test eligibility uses only feature completeness
and the known session clock, without filtering predictions by future stale-target
validity. Audit the resulting extra rows. Every rule shares frozen predictions.
Convert log-return point forecasts with `10000*expm1(y_hat_logret)` before comparing
them with costs in bps. QI values and direction probabilities are not return forecasts.

## Timing and accounting

Decide at t, fill at t+1 minute, and expire at t+6. Five overlapping sleeves each receive
one fifth of a fixed reference capital budget. Fix shares using the decision midpoint;
future fill prices never change stock selection or quantity. Charge actual net share
changes, buying at ask and selling at bid. Unchanged holdings are free; reversals pay
for the full change. Expiry and new entry can offset. Start and finish each session flat.
Commission, impact and borrowing costs are absent; results are a quote-spread replay.

## Thirteen fixed rules

1. Original top/bottom: rank forecasts and select floor(N*10%) stocks per side, each
   side receiving 50% of the sleeve's budget.
2. Cost-adjusted ranking: long score mu minus expected round-trip spread, short score
   minus mu minus expected spread. Keep side counts fixed with disjoint joint assignment.
   Retain negative expected edges to isolate the effect of ranking.
3. Forecast covers cost: require directional return to exceed expected round-trip
   spread. At most the original side counts; unused slots remain cash.
4. Lowest-spread 50%: retain floor(N*50%) by current spread, then take floor(pool*10%)
   per side by forecast.
5. Lowest-spread 25%: the same with floor(N*25%). With 47 stocks, original/50%/25%
   side counts are 4/2/1. Report the concentration difference.
6. Full-spread threshold k=0.5.
7. Full-spread threshold k=1.
8. Full-spread threshold k=1.5.
9. Full-spread threshold k=2.

Rules 6-9 require `abs(mu)>k*current FULL quoted spread`. Select at most the original
side counts by forecast strength; leave unfilled budget in cash.

10. Incremental-cost threshold k=0.5.
11. Incremental-cost threshold k=1.
12. Incremental-cost threshold k=1.5.
13. Incremental-cost threshold k=2.

Rules 10-13 compare the same directional forecast with estimated extra trading cost
relative to letting the known expiring inventory close. Use known expiry shares and
proposed new shares, estimate the additional net entry fee plus the new sleeve's exit
fee using current quotes. All actual fees still use net share changes at execution.

All filters use decision-time spreads; future spreads are for evaluation only. Do not
use full-day or future average liquidity. Open no new sleeve if the eligible pool has
fewer than ten names. Do not enlarge remaining positions to fill unused slots. Report
gross and net exposure so cash substitution is not described as stronger alpha.

## Units and uncertainty

The main table reports mean daily gross PnL, spread cost and net PnL in bps of fixed
reference capital, with activity, orders and exposure. Also report independent five-minute
opportunities and the old script's pair metric. Do not mix bps/day with bps/5min or
gross-notional-2 pair returns with gross-budget-1 returns.

Evaluate the original 84 H1 test dates. Specify the last 20 dates as a chronological
validation segment and the earlier 64 as the first segment before cost results are
generated. This is not a new independent H2 holdout. Report every supplied k and do not
retune using validation results.

Use 2,000 circular five-day-block bootstrap draws, seed=42, for net returns and paired
changes versus original. Also report simultaneous bands across nonbaseline rules.
Cash alone is not profitability, and the largest observed mean is not a confirmed optimum.
