# Common 2024 run: 30 s vs 1 min vs 5 min

All three horizon groups were run on the same data and scored with the same metrics:

* the same 40 US names (`nbbo_pull/symbols_shared40.txt`), calendar 2024, WRDS TAQ NBBO
* balanced accuracy lift, non-overlapping IC with its t statistic, and the gross edge of the top
  10% of forecasts against the round-trip cost (full quoted spread plus 1.288 bps of fees)
* coverage = gross edge / cost, so 1.0 is break even

The headline table uses the common sample: the 169 days every group tested (2024-05-01 to
2024-12-31), 10:00 to 15:53 ET. `results/an_all` has the same metrics on each group's own window.

## Results (common sample)

| Horizon | Model | IC | t | BA lift | Gross (bps) | Cost (bps) | Coverage |
|---|---|---|---|---|---|---|---|
| 30 s | ridge_D | 0.050 | 58 | 0.000 | 0.65 | 6.67 | 0.098 |
| 30 s | LightGBM | 0.053 | 59 | -0.001 | 0.63 | 6.89 | 0.092 |
| 1 min | logit ridge | 0.042 | 34 | 0.076 | 0.67 | 8.73 | 0.076 |
| 1 min | GRU | 0.025 | 20 | 0.080 | 0.28 | 6.45 | 0.044 |
| 5 min | GRU | 0.004 | 0.5 | 0.000 | 0.17 | 4.86 | 0.035 |
| 5 min | LightGBM | 0.001 | 0.6 | 0.001 | 0.17 | 4.74 | 0.036 |

The 30 s and 1 min direction signals are strong statistically, the 5 min signal is not there, and
no horizon recovers more than about a tenth of its trading cost. The 30 s group's own trading
backtest (`results/h30s_backtest`) agrees: 95 of 96 model, strategy and fold threshold choices
came out as no trade, and the one that traded lost $0.77 out of sample.

The result is stable: the 30 s and 1 min IC is positive in all 8 months, no model's 95% day-bootstrap
interval for coverage reaches 0.15, and trading only when the forecast beats the row's own spread plus
fees almost never fires (ridge_D: 0 of 2.4 M rows). Two more checks agree: setting each month's top 10%
cut from the month before gives the same coverage (0.097 vs 0.098 at 30 s, 0.074 vs 0.077 at 1 min), and no
half hour of the day covers more than 0.11 of its cost (the biggest forecasts come right after the open,
when spreads are widest). On every day each group tested (211 days at 1 min, 212 at 5 min) the answer is
the same: 1 min logit ridge coverage 0.076 (95% interval 0.071 to 0.080), 5 min intervals still include zero.

Rushil's Execution Lab, extended to all three horizons (`execution_lab/`), replays every model's saved
forecasts trade by trade against the real quotes: trade only when the forecast beats the spread plus fees
plus 0.5 bps, fill at the next 5 s quote at the ask or bid, hold one horizon. Over the 169 days and 40 names
no main model makes money at the Lab's default costs ($0.003 a share): 30 s ridge_D trades once (net
-$0.15) and LightGBM never; 1 min logit ridge -$89 on 14 trades, GRU -$9,501 on 4,970; 5 min GRU -$1,429
on 680 trades (+$1,579 before costs) and LightGBM -$9,068 on 3,569. With no fees and no buffer every model
loses more. The dashboard is online at https://hft-ihlh27elxq-uc.a.run.app (public, prices hidden under
the WRDS license); the team view with the bid and ask chart is behind Columbia sign-in.

## Slides

`deck/index.html` is the results deck (20 slides, arrow keys to move, N for speaker notes, F for full screen). View it in a browser at
https://raw.githack.com/arnavahuja/hft-forecast-ieor4511/common-run-2024-results/common_run_2024/deck/index.html

`deck/HFT_cross_horizon_results.pptx` is the same deck as an editable PowerPoint (opens in Google Slides
and Canva), with the speaker notes.

## What is here

| Path | What it is |
|---|---|
| `analysis/per_name_breakeven.py` | pooled and per-name IC, gross edge, spread, coverage and breakeven fee for all three horizons (`--common` restricts to the common sample) |
| `analysis/common_ba_lift.py` | balanced accuracy lift for every model on the common sample |
| `analysis/make_charts.py` | the four deck charts and `best_by_horizon.csv` |
| `nbbo_pull/` | the kit each of us used to pull a block of 2024 NBBO days from WRDS into the team bucket |
| `results/an_common`, `results/an_all` | `pooled.csv`, `tail_curve.csv`, `per_name.csv`, `ba_lift.csv` |
| `results/charts` | chart PNGs and `best_by_horizon.csv` |
| `results/h30s_shared` | the 30 s predictions scored with the shared metrics (`score_h30s_shared.py`) |
| `analysis/robustness.py`, `analysis/robust_charts.py` | month by month IC and coverage, trading only when the forecast beats the row's own cost, and 95% day-bootstrap intervals for coverage |
| `analysis/oos_tod.py` | the top 10% cut set from the month before (out of sample), and IC, cost and coverage by half hour |
| `results/robustness` | `monthly.csv`, `gated.csv`, `bootstrap.csv` from `robustness.py`; `oos_cut.csv`, `time_of_day.csv` from `oos_tod.py` |
| `results/robustness_all` | the same files on every day each group tested (`--all-days`) |
| `execution_lab/` | Rushil's Execution Lab at 30 s, 1 min and 5 min: replay of every model on every common day, and the dashboard (see its README) |
| `results/execution_lab` | `summary.csv` and per model and cost setting `days.csv` (one row per day) from `execution_lab/replay_all.py` |
| `results/h30s_backtest` | the 30 s group's backtest summary on full 2024 (protocol us-30s-2024-v1) |

The 30 s pipeline itself (the code from the 30 s group plus our 2024 configs and VM scripts) is in
`backend/hft_forecast/ml/horizons/h30s/us_2024`. The 1 min and 5 min run drivers are on the
`common-run-1min` and `common-run-5min` branches (`common_run/`).

## Where the predictions are

Predictions are too large for git and are built from licensed data, so they stay in the team
bucket `gs://hftf-capstone-1109-taq`:

* 30 s: `runs/h30s_us_full_2024_gpu_20261205T0337Z/` (`out/oos_predictions.parquet`)
* 1 min: `runs/common_h1m_logit_ridge_20261204T1907Z/` and `runs/common_h1m_gru_20261204T2157Z/`
* 5 min: `runs/common_h5m_2024/h5m_run_{base,gru,lgbm,mlp}/`
* 5 s NBBO bars for the 1 min spreads: `us/data/cache/` (catalog in `us/data/catalog/`)
* these results: `runs/common_cross_horizon_2024/`

## Reproduce

With the predictions downloaded (and the 5 s bars for the 40 names in `BARS5S`):

```bash
python analysis/per_name_breakeven.py --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet \
    --bars5s BARS5S --h5m h5m_run_base,h5m_run_gru,h5m_run_lgbm,h5m_run_mlp results/an_common --common
python analysis/common_ba_lift.py oos_predictions.parquet lr.parquet,gru.parquet \
    h5m_run_base,h5m_run_gru,h5m_run_lgbm,h5m_run_mlp results/an_common/ba_lift.csv
python analysis/make_charts.py results/an_common results/charts
```

Drop `--common` to rebuild `results/an_all`.

The robustness checks take the same inputs:

```bash
python analysis/robustness.py --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet --bars5s BARS5S \
    --h5m h5m_run_base,h5m_run_gru,h5m_run_lgbm,h5m_run_mlp results/robustness
python analysis/oos_tod.py --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet --bars5s BARS5S \
    --h5m h5m_run_base,h5m_run_gru,h5m_run_lgbm,h5m_run_mlp results/robustness
python analysis/robust_charts.py results/robustness results/charts
```

Add `--all-days` to `robustness.py` and `oos_tod.py` (output `results/robustness_all`) to use every day each
group tested instead of the common days.
