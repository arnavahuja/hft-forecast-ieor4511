# Cost aware trading for five minute midpoint forecasts

Cost-aware selection substantially reduced quoted-spread expenditure but did not establish
statistically supported positive net returns in this study. Across 47 stocks and 84 H1
out-of-sample sessions, cost-adjusted ranking reduced mean daily spread cost by
**73.2%**, from 207.785 to
55.686 bps of fixed reference capital. Mean net PnL improved
from -201.771 to -59.324 bps/day and remained negative.

The full-spread threshold k=1.5 had a small positive full-period mean of
0.227 bps/day, with a 95% interval
[-0.363, 0.872]. Its mean gross exposure was
only 0.273% of reference capital, and the final-20-session
mean was -0.599 bps/day. This does not establish a
profitable trading rule.

## Data and reproduced forecasts

The inputs are the group's 47-stock one-minute Level-1 NBBO bars for 2024H1. Evaluation
runs from 2024-02-29 through 2024-06-28, covering 84 sessions. This experiment does not use H2.
The original MLP, GRU and Ridge prediction files were unavailable. It reproduces only the
independent Ridge return head of `logit_ridge` under `config_taq_lag1.yaml`, alpha=1,
with the original 12 basic features, uniqueness weights, 40-session historical training
windows and purged walk-forward folds. The separate direction classifier is not fitted.

There are nine folds and 1,397,592 OOS stock-minute predictions. StandardScaler is fitted
on historical training rows only, and every `training_label_end_max` precedes its prediction
timestamp. No model or threshold search was performed. Training retains original
`usable_rows`; test predictions use only complete decision-time features and the known
session clock. This retains 410 rows otherwise removed using future stale-target validity.
All 13 rules share identical frozen prediction keys.

The target is log midpoint return from t+1 to t+6 minutes. The cost comparison uses
`10000*expm1(y_hat_logret)` as a point-prediction conversion to simple-return bps. The
conversion does not make it an unbiased conditional simple-return mean. Neither raw QI
nor classification probabilities are treated as return magnitudes.

## Reconciliation with the group's earlier metric

On the original usable-row test mask the reproduced head has cross-sectional Spearman
IC 0.00535. Under the original script's five-minute long-short pair definition, mean
gross return is 0.1684 bps, decision-time spread proxy is 8.0277 bps, and net is -7.8593 bps.
These magnitudes agree with the earlier group update, but they come from a new reproduction,
not from replaying the original model run.

The old pair has one unit long plus one unit short, gross notional two, and charges each
independent five-minute opportunity. The main replay uses gross budget one, five overlapping
sleeves, net-order costs and daily PnL. **Do not compare bps/day directly with bps/5min,
or gross-notional-two pair returns with gross-budget-one returns.**
`results/legacy_metric_crosscheck.csv` retains both return ranking and the original
forecast/spread ratio ranking. Ratio ranking differs from the directional cost subtraction
tested here.

## Timing and execution accounting

1. Make each decision at t using information observable at t; fill at t+1, expire at t+6.
2. Allocate one fifth of fixed reference capital to each new sleeve. Its two target side
   budgets are 50% each. Fix shares using the decision midpoint, without future-price sizing.
3. Aggregate overlapping sleeves and trade only the net share change. Buy at ask and sell
   at bid; spread cost is `sum(abs(delta_shares)*(ask-bid)/2)`. Unchanged holdings incur
   no fee; reversals pay for the full share change. New entry and expiry may offset.
4. Gross PnL marks the existing shares between consecutive midpoints. Net equals gross
   minus spread cost, reconciled daily to a self-financing cash ledger. Inventory starts
   and finishes at zero. All rules have independent inventories.
5. Use a constant daily reference capital, without compounding, financing or bankruptcy
   stopping rules. No annualized performance is inferred. Commission, market impact,
   borrow costs, capacity, queues and partial fills are absent. These are hypothetical
   quote-spread executions, not a live-trading profitability demonstration.

The current full quoted spread is the expected round-trip cost proxy. Future spreads
are used only to evaluate actual net-order costs. The original quote source can carry
observable stale-flagged quotes; no future-staleness filter selects decisions.

## Fixed rule definitions

- Original: select the highest/lowest floor(N*10%) forecasts, four names on each side.
- Cost-adjusted: long edge mu minus cost; short edge minus mu minus cost. Select four
  per side using a disjoint joint assignment. Keep negative expected edges when necessary
  to isolate ranking changes from abstention.
- Forecast covers cost: directional forecast must exceed the current expected round-trip
  spread. At most four names per side; unused slots remain cash.
- Liquidity filters: retain the current lowest-spread 50% or 25%, then select each tail
  at 10% of the filtered pool. The side counts become two or one, raising concentration.
- Full-spread thresholds: `abs(mu)>k*FULL spread`, with k=0.5, 1, 1.5, 2. Select by forecast
  strength, at most four names per side; do not rescale remaining positions to use cash.
- Incremental-cost thresholds: the same k grid, using known current shares q, scheduled
  expiry e at the next fill, and proposed new sleeve shares a. Estimate extra entry fee
  as `(|a-e|-|e|)*current_half_spread`, then add `|a|*current_half_spread` for the new
  sleeve's expected exit. Normalize by proposed notional before comparison with return.
  Current inventory cancels between the two entry alternatives. Same-direction rolls
  can have lower incremental cost without making the whole trading history free.

No new sleeve opens with fewer than ten eligible names. Selective rules can be one-sided;
both gross and absolute net exposure are reported. Full specifications were fixed before
cost results; see [the translated protocol](PROTOCOL.md).

## Main daily portfolio results

All PnL and cost columns are **mean bps/day of fixed reference capital**. Cost is positive
expenditure. Active decisions means at least one new stock position among the 354 daily
decision opportunities, not the share of individual stock rows passing a gate. Mean gross
exposure uses net holdings over the full trading session and is not margin usage.

| Rule | Gross | Spread cost | Net | Net 95% interval | Active decisions | Mean gross exposure |
|---|---:|---:|---:|---|---:|---:|
| Original top/bottom | 6.014 | 207.785 | -201.771 | [-210.096, -192.018] | 100.00% | 86.437% |
| Cost-adjusted ranking | -3.638 | 55.686 | -59.324 | [-64.850, -53.307] | 100.00% | 68.518% |
| Forecast covers cost | 0.030 | 1.519 | -1.490 | [-2.826, -0.085] | 12.98% | 1.905% |
| Lowest-spread 50% | 3.967 | 91.268 | -87.301 | [-99.694, -75.607] | 100.00% | 87.900% |
| Lowest-spread 25% | -0.654 | 79.744 | -80.398 | [-91.980, -68.888] | 100.00% | 88.656% |
| Full-spread threshold k=0.5 | -1.342 | 9.937 | -11.278 | [-15.097, -7.661] | 59.27% | 14.703% |
| Full-spread threshold k=1 | 0.042 | 1.526 | -1.484 | [-2.824, -0.078] | 12.98% | 1.905% |
| Full-spread threshold k=1.5 | 0.517 | 0.290 | 0.227 | [-0.363, 0.872] | 2.19% | 0.273% |
| Full-spread threshold k=2 | -0.037 | 0.090 | -0.127 | [-0.408, 0.124] | 0.57% | 0.066% |
| Incremental-cost threshold k=0.5 | -1.056 | 7.773 | -8.828 | [-14.224, -3.664] | 88.57% | 29.629% |
| Incremental-cost threshold k=1 | -0.763 | 1.171 | -1.934 | [-4.657, 0.704] | 46.28% | 10.574% |
| Incremental-cost threshold k=1.5 | 0.057 | 0.271 | -0.214 | [-1.196, 0.792] | 13.13% | 1.755% |
| Incremental-cost threshold k=2 | -0.278 | 0.085 | -0.363 | [-1.089, 0.263] | 3.17% | 0.384% |

![Daily cost-aware comparison](results/cost_aware_comparison.png)

## What the experiments establish

Cost-adjusted ranking reduces spread expenditure by 73.2% and net loss magnitude
by 70.6%. The paired improvement over the original rule is
142.447 bps/day, with a 95% interval
[133.586, 150.387]. The simultaneous
band across 12 nonbaseline rules also remains above zero. However, gross PnL changes from
positive to negative, so cheaper ranking does not preserve all the original gross signal.
Improvement versus a losing baseline is not evidence of positive net alpha.

Stricter full-spread thresholds increasingly substitute cash for trading. Smaller losses
alone do not demonstrate stronger forecasts. The small positive k=1.5 mean has an interval
containing zero and is negative in the final segment. Inventory-aware incremental gates
allow more rolls, without establishing robust positive net returns in this sample.

Both liquidity filters reduce expenditure but remain net negative. Reducing side counts
from four to two or one increases concentration. The 25% filter has higher daily turnover
than the original rule despite narrower spreads. Exposure and cost per traded notional
are available alongside returns in `results/strategy_comparison.csv`.

## Forecast magnitude and the cost gap

The median absolute forecast is about 0.147 log-return bps and the 99th percentile about
0.966 bps; the median current spread is 2.342 bps. Only 0.362% of individual stock rows
pass k=1 and 0.051% pass k=1.5. This stock-row pass rate differs from active decision share.

Current spread is also an imperfect proxy for future round-trip cost. For cost-adjusted
independent five-minute sleeves, mean decision-time cost proxy is 0.877 bps/gross-budget-one,
versus 1.151 bps using future entry/exit quotes. These diagnostics do not net across sleeves.
Improved cost estimation or forecast calibration could be studied separately; neither has
been shown here to produce positive net PnL.

## Chronological validation and uncertainty

Before generating cost results, the final 20 dates, 2024-05-31 through 2024-06-28, were
designated as a validation segment; the earlier 64 form the first segment. Models retain
the original rolling historical training, so later folds may use earlier validation dates
once they have become history. This is a chronological check, not a new independent H2
holdout. All supplied k values are reported, without retuning on the final segment.

| Rule | Earlier 64 net bps/day | Final 20 net bps/day | Final 20 net 95% interval |
|---|---:|---:|---|
| Original top/bottom | -204.773 | -192.165 | [-216.935, -165.385] |
| Cost-adjusted ranking | -60.959 | -54.094 | [-61.904, -46.637] |
| Forecast covers cost | -1.183 | -2.471 | [-5.188, -0.358] |
| Lowest-spread 50% | -94.522 | -64.194 | [-91.394, -39.573] |
| Lowest-spread 25% | -86.205 | -61.817 | [-81.905, -43.258] |
| Full-spread threshold k=0.5 | -13.054 | -5.595 | [-13.934, 0.673] |
| Full-spread threshold k=1 | -1.175 | -2.471 | [-5.188, -0.358] |
| Full-spread threshold k=1.5 | 0.486 | -0.599 | [-1.884, 0.478] |
| Full-spread threshold k=2 | -0.129 | -0.118 | [-0.683, 0.475] |
| Incremental-cost threshold k=0.5 | -12.092 | 1.616 | [-5.039, 7.888] |
| Incremental-cost threshold k=1 | -1.548 | -3.168 | [-7.944, 0.770] |
| Incremental-cost threshold k=1.5 | -0.078 | -0.651 | [-2.313, 0.606] |
| Incremental-cost threshold k=2 | -0.378 | -0.316 | [-0.911, 0.222] |

![Threshold sensitivity and chronological validation](results/threshold_validation.png)

Intervals use 2,000 circular five-session-block bootstrap draws, seed=42, with shared
dates across rules for paired inference. They condition on the frozen forecasts and do
not include model retraining uncertainty. The table intervals are pointwise; the full
summary also reports simultaneous bands for improvements versus original. The largest
mean among several candidates is not an independent post-selection profitability test.

## Independent five minute opportunity diagnostics

Each minute is treated as a new opportunity with initial gross budget one, without
offsetting other sleeves. Unused threshold slots remain cash, so these are not conditional
returns per executed trade. Units and sizing differ from the main net-inventory daily
replay; the difference between tables is not a pure estimate of netting savings.

| Rule | Gross bps/5min | Spread cost | Net bps/5min | Mean new sleeve gross |
|---|---:|---:|---:|---:|
| Original top/bottom | 0.08506 | 3.92718 | -3.84212 | 100.000% |
| Cost-adjusted ranking | -0.05133 | 1.15113 | -1.20246 | 100.000% |
| Forecast covers cost | 0.00043 | 0.02312 | -0.02269 | 2.104% |
| Lowest-spread 50% | 0.05618 | 1.59336 | -1.53717 | 100.000% |
| Lowest-spread 25% | -0.00900 | 1.27666 | -1.28566 | 100.000% |
| Full-spread threshold k=0.5 | -0.01890 | 0.17829 | -0.19720 | 16.299% |
| Full-spread threshold k=1 | 0.00060 | 0.02320 | -0.02260 | 2.104% |
| Full-spread threshold k=1.5 | 0.00731 | 0.00425 | 0.00306 | 0.301% |
| Full-spread threshold k=2 | -0.00052 | 0.00130 | -0.00182 | 0.073% |
| Incremental-cost threshold k=0.5 | -0.01483 | 0.39377 | -0.40860 | 32.911% |
| Incremental-cost threshold k=1 | -0.01076 | 0.11522 | -0.12598 | 11.663% |
| Incremental-cost threshold k=1.5 | 0.00081 | 0.02346 | -0.02265 | 1.936% |
| Incremental-cost threshold k=2 | -0.00392 | 0.00622 | -0.01014 | 0.424% |

## Reproduction

Run the following from the repository root in a Python 3.12+ project environment.
Supply authorized local one-minute quote files, one `<SYMBOL>.parquet` per stock, with
the canonical UTC bar-end schema required by the original config. This publication
does not distribute quotes, row-level predictions or minute ledgers. The portable
drivers accept paths rather than embedding a researcher's machine-specific folders.

```bash
python -m pip install -e '.[dev]'
python -m pip install matplotlib

python backend/hft_forecast/ml/horizons/h5m/research/cost_aware/scripts/reproduce_forecasts.py \
  --quotes /path/to/authorized/minute_quotes \
  --out /path/to/new/forecasts

python -m hft_forecast.ml.horizons.h5m.cost_aware \
  --predictions /path/to/new/forecasts/predictions.parquet \
  --quotes /path/to/authorized/minute_quotes \
  --out /path/to/new/cost_results

python backend/hft_forecast/ml/horizons/h5m/research/cost_aware/scripts/legacy_crosscheck.py \
  --predictions /path/to/new/forecasts/predictions.parquet \
  --quotes /path/to/authorized/minute_quotes \
  --out /path/to/new/cost_results

python backend/hft_forecast/ml/horizons/h5m/research/cost_aware/scripts/plot_results.py \
  --results /path/to/new/cost_results

pytest tests/unit/ml/test_h5m_cost_aware.py tests/unit/ml/test_h5m_signal_decay.py
```

Use new output directories and preserve past trials. The replay intentionally requires
the protocol's 84 H1 evaluation dates; another sample needs a new research specification.
The published figures and tables preserve the completed run rather than silently replacing
it with a newly generated run. Floating-point/library version differences may change hashes.

## Published files and provenance

- `results/strategy_comparison.csv`: all 13 rules, PnL, activity, exposure, turnover and
  paired intervals. `total_orders` counts nonzero stock-level net orders, not round trips.
- `results/strategy_summary.csv`: all/earlier64/final20 segments and simultaneous bands.
- `results/daily_portfolio.csv`: daily aggregates of net inventory and self-financing PnL.
- `results/daily_vintages.csv` and `five_minute_summary.csv`: independent opportunity diagnostics.
- `results/legacy_metric_crosscheck.csv`: the original pair definitions on both row masks.
- `results/forecast_cost_profile.csv`: forecast magnitude and stock-row gate coverage.
- `results/analysis_manifest.json` and `forecast_manifest.json`: original hashes, fold
  scaling/coefficients, training cutoffs, settings and versions, with local paths replaced
  by `LOCAL_ONLY` placeholders. No raw quotes or per-row predictions are included.
- `publication_manifest.json`: hashes of the prepared English research package.
- `PROTOCOL.md`: English translation of the protocol recorded before cost results.

The replay reconciles net=gross-cost with its cash ledger and verifies flat closing
inventory daily. Nineteen cost tests cover spread charges, unchanged rolls, reversals,
causal sizing/selection, disjoint assignments, cash allocation and gate semantics.
Twenty-four signal-decay tests validate the companion utility used for UTC alignment
and bootstrap indices. Shared engines, labels, CV and models are unchanged.

The next direct validation is to rerun the same rules on the group's original frozen
MLP/GRU predictions and test cost/forecast calibration on an independent sample. Current
evidence supports loss reduction, without establishing a profitable execution rule.

Original frozen prediction SHA-256:
`6065016f5bcaaf7ad5a8eb98461aeefe8f92ee6e31049f7b5480145bce8debd2`

Original replay implementation SHA-256:
`8a24ebfd0fa51403303dd1d5ffe6027a951ef7844f5be5a74977f30f35531498`
