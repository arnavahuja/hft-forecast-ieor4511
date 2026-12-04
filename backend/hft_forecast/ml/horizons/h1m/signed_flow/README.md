# Trade-level buyer and seller signing (US, 60 s horizon)

Mr. Shi's third point (Nov 27): use buyer- versus seller-initiated trades (Lee and Ready 1991;
Ellis, Michaely and O'Hara 2000; Jurkatis 2022). The `trade_flow` feature set does this at the
bar level, because a 5 s trade bar only carries volume, trade count and VWAP: the bar's VWAP is
compared with the previous bar's mid. This study signs **each trade** instead, on WRDS, and
checks whether that forecasts better.

Why it was worth trying: on the China L2 data, where the true side of every trade is known,
per-trade classification kept about half of the order-flow signal and per-bar classification
kept none of it (`cn_l2/README.md`, "Trade direction").

## The data: `taq_signed_trade_bars`

`hftf data pull-taq ... --signed` adds a third dataset next to the quote and trade bars.
For every trade in `taqm_<year>.ctm_<day>` (`tr_corr = '00'`, as in the trade bars) the query
finds the filtered NBBO in force strictly before it (ordered by `time_m`, `time_m_nano` and the
sequence numbers; quotes from 5 minutes before the open so the opening trades have one), signs
the trade four ways, and sums into the same 5 s bars:

| Rule | Buyer-initiated when | At the mid |
|---|---|---|
| `quote` | price above the mid | unknown (0) |
| `tick` | last non-zero price change was up | n/a |
| `lr` (Lee-Ready) | quote rule | tick rule |
| `emo` (Ellis-Michaely-O'Hara) | at the ask (at the bid: seller) | tick rule inside the quotes |

Columns per bar: `volume`, `n_trades`, `{rule}_buy_volume` and `{rule}_sell_volume` for each
rule, `lr_buy_trades`, `lr_sell_trades`, `mid_volume` (traded exactly at the mid) and
`outside_volume` (outside the quotes). All aggregation runs on WRDS, so a stock-month is a few
hundred kB and one AAPL session takes about 10 s.

Checks:
- `verify_signing.py AAPL 2024-03-05` pulls the raw trades and quotes and applies the same
  rules in polars: identical to the WRDS result in all 4,680 bars, for every rule.
- The full 2024 pull (50 names in `symbols.txt`, 600 stock-months) has exactly as many bars
  as the trade bars, and in 60 sampled stock-months the volume and trade count match exactly.
- Across names, Lee-Ready calls 44% to 51% of volume buyer-initiated; 12% to 20% of volume
  prints exactly at the mid and 4% to 12% outside the quotes (mostly off-exchange prints).

## Does it forecast better?

`build.py` builds every feature set in `h1m/config.yaml` exactly as the pipeline does (quote
bars, trade bars, session columns, `basic`, `ofi`, `quote_dynamics`, `trade_flow`,
`session_context`, `mid_twap` labels), adds the same `trade_flow` columns rebuilt from the
per-trade signs (`f_tl_*`), and samples every 30 s. `evaluate.py` fits least squares on
clipped, standardized features (January to August 2024) and scores September to December:
84 days, 50 names, 8.1 M rows, identical rows for every set. IC is Spearman over all names and
times in a day, averaged over days; the paired test is on the per-day IC difference.

| Features | IC Sep-Dec | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|
| A: h1m features as configured (bar-level `trade_flow`) | 0.1472 | 0.1327 | 0.1498 | 0.1497 | 0.1558 |
| B: A without `trade_flow` | 0.1477 | 0.1329 | 0.1503 | 0.1505 | 0.1562 |
| C: trade-level in place of `trade_flow` (same 5 columns) | **0.1506** | 0.1355 | 0.1520 | 0.1549 | 0.1594 |
| C2: trade-level Lee-Ready only (3 columns) | 0.1493 | 0.1341 | 0.1513 | 0.1532 | 0.1580 |
| C3: all trade-level columns in place of `trade_flow` | 0.1508 | 0.1357 | 0.1523 | 0.1550 | 0.1597 |
| D: A plus all trade-level columns | **0.1516** | 0.1367 | 0.1529 | 0.1559 | 0.1602 |

Paired against A, per day:

| | Mean daily IC gain | t | Days better |
|---|---|---|---|
| B: drop `trade_flow` | +0.0005 | 8.0 | 79% |
| C: trade-level in its place | +0.0034 | 14.2 | 94% (79 of 84) |
| D: add trade-level to A | +0.0044 | 17.3 | 96% (81 of 84) |

What this says:
- **The bar-level `trade_flow` adds nothing once the other features are in**; the model is
  slightly better without it. This is the China result again.
- **Trade-level signing adds a small, very consistent gain**: +0.003 to +0.004 IC, about 2% to
  3% relative, better on 94% to 96% of test days and in every test month.
- On its own `f_trade_sign` (bar-level, IC 0.086) ranks above the trade-level Lee-Ready sign
  (0.067), but comparing the bar's VWAP with the previous mid mostly restates the price and
  quote moves the other features already have. The per-print signs carry information the
  model does not otherwise see. Single-feature ICs are in `results/single_feature_ic.csv`.
- Longer flow windows (Mr. Shi's first point) are weak here: Lee-Ready imbalance over 5 and
  30 min scores IC 0.018 and 0.006, and the since-open imbalances are near zero.

Caveats: a linear model, not the configured `logit_ridge`; one fixed split rather than the
walk-forward CV; the cross-sectional `f_mkt_*` / `f_rel_*` columns are left out of every set.

## Reproducing

From the repo root, with `WRDS_USERNAME` in `.env` and `~/.pgpass` made once
(`python -c "import wrds; wrds.Connection()"`):

```bash
PULL_ARGS=--signed bash backend/hft_forecast/ml/horizons/h1m/signed_flow/pull_parallel.sh
python backend/hft_forecast/ml/horizons/h1m/signed_flow/build.py data/signed_flow_feat 5
python backend/hft_forecast/ml/horizons/h1m/signed_flow/evaluate.py data/signed_flow_feat backend/hft_forecast/ml/horizons/h1m/signed_flow/results
```

The pull runs 5 workers with their own manifests and merges them into `sp_2024_5s`; quote and
trade months already cached are read from disk. The 2024 pull (quotes, trades and signed
trades for 50 names) is also in `gs://hftf-capstone-1109-taq/us/`, laid out as `data/` so the
manifest paths resolve: `gcloud storage rsync -r gs://hftf-capstone-1109-taq/us/ .`
