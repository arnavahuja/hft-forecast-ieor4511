# Signal decay with fixed scores on a five second quote grid

This offline experiment evaluates existing scores without retraining or changing shared
ML interfaces. Keep the original minute decision times, stocks, feature definitions,
prediction head and saved OOS scores. Refine only future midpoint observations to true
5-second bars:

`y(t,d) = log Mid(t+d+300s) - log Mid(t+d)`, where `Mid=(bid+ask)/2`.

Delays default to 0, 5, 10, 15, 20, 30, 45, 60, 90 and 120 seconds. At d=30,
entry is t+30s and exit is t+330s, preserving the 300-second holding period. Do not
forward-fill each minute score to twelve decision times, retrain for every delay, or
reinterpret `f_logret_5` as five 5-second bars.

## Completed real data experiment

The study completed on 2026-11-13 used true WRDS 5-second NBBO bars for 47 stocks and
84 H1 evaluation dates, with fixed QI, microprice and reversal scores reconstructed from
original minute inputs. QI Rank IC was 0.03426 at d=0, 0.01569 at 5s, 0.01046 at 10s,
0.00265 at 30s and 0.00027 at 60s. The pointwise date-block 95% interval at 30s included
zero. Original model prediction files were unavailable; these are feature-score results
without retraining. Raw quotes remain local. Interpolating minute bars cannot recreate
the required second-level price paths.

The separate [cost study](research/cost_aware/README.md) uses newly reproduced Ridge
return predictions. Its economic results do not come from these dimensionless feature
scores. The cost replay reuses this module's UTC validation and bootstrap utilities.

## Metrics and alignment

Primary: cross-sectional Spearman Rank IC. Pearson IC is also reported. Compute across
stocks per minute, average within each date, then weight dates equally. Every score and
delay shares the same stocks per decision and common minutes with defined correlations.
This prevents changing coverage from masquerading as decay.

Entry and exit require exact timestamp matches. Missing bars do not shift rows, change
holding periods or borrow another day's prices. Exchange-calendar session boundaries,
DST and half days are respected. Reading one quote session at a time limits memory.
Original feature-cache input preserves warmup and usable-row selection. With model
predictions, scores are also restricted to the saved OOS keys.

## Reproduction using local data

Run from the repository root in the project Python environment. Plotting additionally
requires `matplotlib`. Supply authorized original minute feature caches, saved OOS
predictions if available, and genuine 5-second quote bars. Paths below are placeholders.

```bash
python -m pip install matplotlib
export HFTF_DATA_DIR="/path/to/original_minute_research_store"
python -m hft_forecast.ml.horizons.h5m.signal_decay \
  --scores-config backend/hft_forecast/ml/horizons/h5m/config_taq.yaml \
  --bars-cache "/path/to/separate_5s_research_store" \
  --predictions "$HFTF_DATA_DIR/runs/a569afa2eba8/predictions.parquet" \
  --model logit_ridge --score f_imbalance \
  --start 2024-02-29 --end 2024-06-28 \
  --out "$HFTF_DATA_DIR/reports/signal_decay_5s_T1_QI_v1"
```

In PowerShell set `$env:HFTF_DATA_DIR` and use backticks for continuations; the arguments
are identical. Run `python -m hft_forecast.ml.horizons.h5m.signal_decay --help` for options.

The T1 run ID above is from the group's research log and its predictions must exist.
Without that run, omit `--predictions` and `--model` for feature-score research on original
usable rows. Do not describe that sample as exactly the T1 OOS sample.

Repeat `--score` for planned comparisons: `f_imbalance`, `f_microprice_bps`, `reversal_5m`,
`y_hat_logret` and/or `direction_score`. Reversal is fixed as `-f_logret_5`; direction
score is `p_up-p_down`. Preselect the primary score instead of choosing the best curve.

Use matching config/run/model combinations for MLP and GRU. T6 uses
`config_taq_flow_mlp.yaml`, run `cac38dec1522`, model `h5m_mlp`; T7 uses
`config_taq_flow_gru.yaml`, run `87aee1143379`, model `h5m_gru`. Saved OOS predictions
suffice without checkpoints or scalers. For model-only analysis omit `--scores-config`:

```bash
python -m hft_forecast.ml.horizons.h5m.signal_decay \
  --predictions "/path/to/runs/cac38dec1522/predictions.parquet" \
  --model h5m_mlp --score y_hat_logret \
  --bars-cache "/path/to/separate_5s_research_store" \
  --out "/path/to/new/signal_decay_5s_T6_v1"
```

`--bars-cache` reads TAQ cache `meta.json`, selecting frequency=5s,
dataset=taq_nbbo_bars and the latest cumulative version per stock. It never logs in or
downloads missing data. For curated flat quote files use `--bars-5s /path/to/quotes`
instead. Do not pass a root mixing cache versions, trades and duplicate sessions.
Duplicate keys raise an error rather than being silently dropped.

Original feature-cache input retains the decision midpoint and compares it with the
d=0 5-second midpoint in `coverage.csv`. Differences above 0.01 bp require an audit of
sources, quote filters, bar-end conventions and adjustments before interpreting curves.
This diagnostic neither replaces scores nor silently excludes mismatches. It is not
available when model-only predictions omit original midpoint.

`--scores <file-or-directory> --score <column>` accepts frozen Parquet scores with
`timestamp`, `instrument_id` and score columns on the original minute decision grid.
An existing `label_valid` mask is inherited. Prefer `--scores-config` for the full
original feature usable-row mask.

## Obtaining missing quotes

Use the repository's `pull-taq` under an institution-authorized WRDS account. Quote bars
are sufficient; raw ticks, trades and level-2 are unnecessary. Prefer same-source,
same-filter 5-second bars already available from another group. Keep minute and 5-second
caches separate. Audit a short 47-stock pilot before downloading all research dates;
a nine-stock pilot is not equivalent to the original cross-sectional IC sample.

Prepare `h5m_symbols.txt` with the original config's instruments, one per line, then:

```bash
export HFTF_DATA_DIR="/path/to/separate_5s_research_store"
hftf data pull-taq --manifest sp47_2024h1_decay_5s \
  --symbols-file h5m_symbols.txt --start 2024-02-29 --end 2024-06-28 \
  --grid 5s --no-trades
```

For connection/Duo issues the group's `scripts/pull_taq_onecon.py` can wrap the same
command. Credentials remain local. For analysis point `HFTF_DATA_DIR` back to original
minute features and pass the 5-second cache separately. Do not change the model grid to
5s or train a new 5-second dataset for this fixed-score experiment.

## Outputs and interpretation

Choose a new or empty output directory and preserve all previously inspected results.

| Output | Contents |
|---|---|
| `decay_ic.png` / `.pdf` | Pearson and Rank IC curves; pointwise 95% intervals |
| `decay_paired_change.png` / `.pdf` | Paired changes from d=0 and intervals |
| `decay_summary.csv` | Means, intervals, simultaneous delay bands and paired changes |
| `daily_ic.csv` | Date/score/delay IC, minute and stock-minute counts |
| `minute_ic/*.parquet` | Common-sample minute correlations for audit |
| `coverage.csv` | Candidate, endpoint, common/evaluable sample counts and stale shares |
| `decision_scores.parquet` | Frozen decisions/scores shared by all delays |
| `manifest.json` | Settings, seed, provenance, code/score hashes, versions and dates |
| `report.md` | English result summary and interpretation limits |

Default intervals use 2,000 circular moving-block bootstrap draws of five valid dates,
with shared indices across scores and delays. PNG/PDF shading is pointwise; CSV
simultaneous bands cover delays within a score/metric, not all scores/metrics jointly.
Fewer than 20 dates is a pilot. Preserve planned 2/5/10-day block sensitivity runs.

A confidence interval containing zero does not establish zero signal: consider width
and paired changes from d=0. A shifted five-minute label removes its earliest d seconds
and adds d seconds at the end, so decay alone cannot locate all alpha in the removed
interval. Timing finer than five seconds is not identified. Midpoint predictability
does not establish executable net returns or profitable execution algorithms.

Observable stale-flagged endpoints are retained and reported by default. No additional
filling of missing bars is performed. `--exclude-stale` selects on future quote activity
and must be disclosed as sensitivity analysis. Original OOS provenance still needs an
audit because fold markers alone do not prove leakage-free predictions. H2 already
inspected by the group is not an untouched holdout for further exploration.

## Synthetic validation

```bash
python -m hft_forecast.ml.horizons.h5m.signal_decay \
  --demo --out /path/to/new/SYNTHETIC_DEMO
pytest tests/unit/ml/test_h5m_signal_decay.py
```

The demo embeds a known next-bar signal and labels all outputs synthetic. It validates
timing, statistics and export only, not real-market IC. Tests cover exact and missing-bar
alignment, common samples, undefined correlations, unchanged minute scores, midpoint
validation, time zones, half days, close boundaries, stale policies, paired bootstrap,
latest cache versions and OOS model selection.
