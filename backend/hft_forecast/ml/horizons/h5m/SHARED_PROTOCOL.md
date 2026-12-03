# Five minute implementation of the shared US L1 protocol

The current benchmark uses the exact US shared40 universe and calendar 2024, genuine
midpoint averages strictly after decisions, one observation per horizon, day-level
inference and full quoted spread plus explicitly supplied round-trip fees and taxes.
Minute feature definitions and existing model architectures are preserved. The separate
entry point prevents historical H1/H2 trials from silently changing meaning or hashes.

| Decision | Source and adopted behavior |
|---|---|
| US universe | Exact contents and order of `symbols_shared40.txt`; no availability-based trimming |
| Averaging boundaries | `ml/datasets.py::_label_price`: `(t,t+w]` and `(t+H,t+H+w]` |
| Price | h1m `config.yaml`: `mid_twap`, the duration-weighted NBBO midpoint of each bar, never trade price or trade VWAP |
| Five-minute window | Team's explicit 75s requirement, replacing 1min's 15s; 15 genuine 5s bars per endpoint |
| Dead zone | h1m `config.yaml` default fixed 1.0 log-return bps, replacing historical h5m 3.0 bps |
| Warmup/cooldown | h1m defaults of 60s each; complete future windows must also fit before close |
| CV | h1m `run_pipeline.py`: rolling 40 historical sessions / 10 test sessions, seed 42 |
| Balanced accuracy | `run_metrics.py`: pooled three-class balanced accuracy minus 1/3; absent classes yield undefined |
| IC | `run_metrics.py`: pooled Spearman on horizon samples, plus a t-statistic of per-day pooled ICs; daily mean IC is also published |
| Gross edge | `run_metrics.py`: forecast-direction-signed realized log return in bps for the pooled top absolute-forecast decile |
| Cost proxy | `run_metrics.py`: FULL current quoted spread plus extra round-trip charges |

Calendar 2024 is the user's explicit instruction. The 1min source still has some H1
drivers; those dates do not override the full-year requirement. With 252 NYSE sessions
and the first 40 used for training, common OOS dates start on 2024-02-29, provided all
required inputs exist. H2 has been inspected before and is not an untouched holdout.

Two correctness fixes deliberately go beyond a literal copy of 1min:

1. Its averaged-price helper extends the target to `t+H+w`, while its shared label maker
   still timestamps the label end at `t+H`. Here `label_end_timestamp=t+375s`. Purging,
   training cutoffs, close handling and uniqueness weights use that actual endpoint;
   the embargo is conservatively rounded to seven minute bars.
2. Its metric helper keeps every nth row. Missing rows and different warmups can move
   the clock differently for each stock. Here every model/name uses exchange-open
   clock anchors where `seconds_since_open % 300 == 0`, without repacking missing rows.

## Exact label and feature separation

For a decision t, let `p(u)` be the selected quote midpoint bar value at timestamp u.
With the default `mid_twap`, a bar ending at t+5s covers only the first future 5s interval.

```
P_start(t) = mean(p(t+5s), p(t+10s), ..., p(t+75s))
P_end(t)   = mean(p(t+305s), p(t+310s), ..., p(t+375s))
y(t)       = log(P_end(t)) - log(P_start(t))
```

The decision bar and all backward-looking averages are excluded from the first window.
All 15 exact timestamps must exist in each endpoint window. No interpolation, shortened
windows, event-weighted substitution or row-shift across gaps is performed. With stale
target filtering enabled, all window observations must have valid, non-stale flags.
Exchange-session closes, DST and early closes are enforced.

Default `mid_twap` matches the 1min group's selected label price. The historical exported
5s files may contain only snapshot `mid`; they are insufficient for this default. A
snapshot-only run must explicitly set `label_price: mid`, retain a different fingerprint
and disclose that price convention. The code never fabricates TWAP from snapshots.

Features are computed first on original minute quotes. The future averaging columns
are joined afterward and have no `f_` prefix; they cannot enter the model design matrix.
Minute and fine snapshot midpoint values must agree at common timestamps before joining
the two sources. Incomplete windows are excluded from label-based scoring, while saved
predictions are generated using only finite features and known session-clock boundaries.
Future stale status never determines whether a prediction is generated.

Samples at 300s spacing share the adjacent averaged endpoint window. This follows the
once-per-horizon convention. If the teams require disjoint label windows, they must agree
on a different sampling interval. On a one-minute decision grid the earliest disjoint
spacing is 420s. Use the same definition across groups before comparing ICs.
IC t-statistics use days, not a pooled stock-minute sample size. `ic` is pooled Spearman,
as in 1min; `ic_daily_mean` is the equally weighted daily mean underlying `ic_t`.

## Fees, taxes and the meaning of coverage

The headline denominator is:

```
roundtrip_cost_bps = FULL decision-time quoted spread_bps
                    + all round-trip fees_bps + all round-trip taxes_bps
coverage_ratio     = mean signed gross log-return bps / mean round-trip cost bps
```

`fees_bps` covers both sides' commissions and exchange/regulatory fees. `taxes_bps` covers
applicable taxes over the complete round trip; do not enter a one-side rate without
converting it to the required total. Rates must be normalized to bps of traded reference
notional, with venue/date/side assumptions documented in `costs.source`. Borrowing,
financing or impact, if applicable to the intended execution, need further explicit
scenario charges; this ratio alone does not establish executable profitability.

The 1min tool defaults its combined extra-charge parameter to zero but provides no
verified fee schedule. Copying that zero would not satisfy 'all fees and taxes'. The
new config therefore leaves rates unset. Training can save forecasts before the rates
are known. To publish the shared metric table, pass both rates and their source to
training or run scoring afterward. Zero is accepted only as an explicit scenario,
not silently represented as an empirically verified all-in schedule.

This is the full-spread benchmark proxy. It neither halves the spread nor double-counts
spread already embedded in hypothetical bid/ask fills. The historical cost-aware replay
uses a different net-inventory execution ledger and remains a separate old study.

The top-decile definition is the pooled OOS absolute-score decile, including ties, as in
1min. It is a descriptive score-bin metric: its threshold uses the scored distribution
and is not a causal live trading rule. Do not describe coverage above one as an executed
net-profit backtest. A causal strategy needs a historical threshold and an execution replay.

## Commands

Run from the repository root in the project environment. Paths are examples for authorized
local data and are not files supplied in Git. Native TAQ manifests or curated flat quote
files/directories are accepted. Do not pass a cache root containing multiple versions.

Use Python 3.12 or later and install the project with `python -m pip install -e .`.
MLP and GRU need the `ml` extra. The LightGBM preset needs LightGBM and its platform
runtime. An environment reading local Parquet data does not need WRDS credentials.

```bash
# Audit all 40 names and every requested session; never silently skip missing stocks.
python -m hft_forecast.ml.horizons.h5m.shared check-data \
  --config backend/hft_forecast/ml/horizons/h5m/config_shared_2024.yaml \
  --minute-quotes /path/to/minute_manifest.yaml \
  --label-quotes /path/to/5s_manifest.yaml --out /path/to/coverage.json

# Build features/labels. Fine-quote data are read one instrument at a time.
python -m hft_forecast.ml.horizons.h5m.shared build \
  --config backend/hft_forecast/ml/horizons/h5m/config_shared_2024.yaml \
  --minute-quotes /path/to/minute_manifest.yaml \
  --label-quotes /path/to/5s_manifest.yaml --out /path/to/new_dataset

# Train and save forecasts. Set fees in the config first to score in the same command.
python -m hft_forecast.ml.horizons.h5m.shared train \
  --config backend/hft_forecast/ml/horizons/h5m/config_shared_2024.yaml \
  --dataset /path/to/new_dataset --out /path/to/new_run

# Score saved forecasts once the team supplies fees_bps, taxes_bps and their source.
python -m hft_forecast.ml.horizons.h5m.shared score \
  --config /path/to/config_with_verified_costs.yaml \
  --predictions /path/to/new_run/predictions.parquet --out /path/to/new_report
```

To preserve the old MLP or GRU model/feature architecture, add the following argument
to both build and train. It imports **only features and the configured model**; shared
universe, dates, labels, CV and costs continue to come from the new benchmark config.

```
--model-config backend/hft_forecast/ml/horizons/h5m/config_taq_flow_mlp.yaml
# or config_taq_flow_gru.yaml, config_taq_flow_lgbm.yaml, config_taq_flow.yaml
```

GRU configurations without the sequence feature set are rejected. The momentum baseline
uses `f_logret_5` on the minute grid, preserving five-minute rather than 25-second momentum.
All configured models are scored on identical keys. Historical saved predictions cannot
be rescored against new labels: train the models again on the new target.

To compare a new cost scenario without retraining, use `score --predictions <new_run>/predictions.parquet`
with the same forecast configuration, explicit new rates and a new output directory.
Fees do not affect dataset or forecast hashes, but the full run configuration records them.

### Pulling missing data

The existing institutional WRDS path supports the required `mid_twap` by default. Keep
the two manifest names distinct; the minute bars are for unchanged feature definitions,
and the fine bars are for the 75s label. Both pulls use the identical universe and dates.

```bash
hftf data pull-taq --manifest shared40_2024_1min \
  --symbols-file backend/hft_forecast/ml/horizons/h5m/symbols_shared40.txt \
  --start 2024-01-01 --end 2024-12-31 --grid 1min --no-trades
hftf data pull-taq --manifest shared40_2024_5s \
  --symbols-file backend/hft_forecast/ml/horizons/h5m/symbols_shared40.txt \
  --start 2024-01-01 --end 2024-12-31 --grid 5s --no-trades
```

These commands require authorized WRDS access and complete manifests before the official
build. No automatic live pull occurs during audit/build/train. Existing authorized bars
can be reused when their universe, dates, schema and quote conventions pass the checks.
Native TAQ exports can omit buckets before a stock's first valid quote of the session.
Coverage records these opening gaps and still rejects missing sessions, gaps after the
first quote, or off-grid timestamps in benchmark mode. Any stock-day with no valid
forward labels is reported in the build coverage. The walk-forward schedule keeps its
original dates, including when a test day's forecasts cannot be scored.

## Outputs, memory and validation

Datasets retain the exact protocol, requested universe/dates, source hashes, actual
coverage and label end. Partial builds do not receive a complete dataset marker. Runs
retain configurations, fold cutoffs, environment, frozen predictions and three-metric
tables. Fine quote data and per-row predictions remain local.

Features are stored as float32. Only one 40/10-session minute-feature fold is materialized
for a fitter, preserving the existing float64 Forecaster interface. A full-year 5s
design matrix or a whole-universe/year sequence tensor is not constructed.

```
pytest tests/unit/ml/test_h5m_shared_protocol.py
```

Tests cover exact window membership, gaps/stale observations, close/DST/half-day guards,
price-column isolation, clock sampling, all-in cost units, missing classes, daily t,
matching model samples, manifest slicing, causal prediction eligibility, provenance and
an end-to-end synthetic build/train/score run. Synthetic validation is not a new real
2024 performance result. Old aggregate research results remain historical and unchanged.
