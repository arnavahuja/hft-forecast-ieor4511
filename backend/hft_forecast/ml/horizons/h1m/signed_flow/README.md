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
walk-forward CV. The walk-forward runs are below.

### With the cross-stock columns

The pipeline adds, for each source in `datasets.CROSS_SOURCES`, the equal-weighted mean over
the 50 names at that time (`f_mkt_*`) and each name's deviation from it (`f_rel_*`). The
trade-level Lee-Ready imbalance is now one of those sources. Sets marked X add them:

| Features | IC Sep-Dec | Paired gain | t | Days better |
|---|---|---|---|---|
| AX: A + cross-stock | 0.1477 | +0.0004 vs A | 2.5 | 64% |
| DX: D + cross-stock | **0.1520** | +0.0043 vs AX | 17.1 | 98% |

The cross-stock columns add little on top of either set; the trade-level gain is the same
with or without them. On their own, the market's 1 minute Lee-Ready imbalance
(`f_mkt_tl_imb_lr_12`) has IC 0.026 for every name's next minute, against 0.042 for the name's
own imbalance and 0.037 for its deviation from the market: the market's buying does forecast,
but the linear model already gets most of it from the names' own flow and returns.

### Where the gain comes from

The same paired test (D against A) inside groups of rows, `results/breakdown.csv`. Liquidity
terciles are by each name's mean quoted spread over January to August:

| Group | IC of A | IC of D | Gain | t | Days better |
|---|---|---|---|---|---|
| tight spread | 0.1186 | 0.1210 | +0.0024 | 6.0 | 73% |
| middle | 0.1375 | 0.1403 | +0.0028 | 7.8 | 80% |
| wide spread | 0.1908 | 0.1991 | **+0.0083** | 19.3 | 100% |
| 10:00 to 11:30 | 0.1456 | 0.1500 | +0.0044 | 14.6 | 96% |
| 11:30 to 14:00 | 0.1536 | 0.1582 | +0.0046 | 13.0 | 89% |
| 14:00 to 15:30 | 0.1448 | 0.1488 | +0.0040 | 7.8 | 80% |
| 15:30 to 16:00 | 0.1349 | 0.1382 | +0.0033 | 4.7 | 67% |

Trade-level signing helps most where trades are fewest and each one says the most: in the
widest-spread third of the names the gain is three times as large and positive on every one
of the 84 test days. Across the session it is flat until the last half hour. (The first 30
minutes have no rows: the 360-bar features are not filled until 10:00.)

### Who is trading: venue, size and retail

`hftf data pull-taq ... --split` adds `taq_flow_split_bars`: the Lee-Ready buy and sell volume
of each bar split by venue (off-exchange prints, TAQ exchange code `D`, against lit), by size
(odd lots under 100 shares, blocks of 10,000 or more) and a retail estimate, the sub-penny
rule of Boehmer, Jones, Zhang and Zhang (2021): an off-exchange print a fraction of a cent above
a round cent is a retail buy that got price improvement, a fraction below is a retail sell.
The `flow_split` feature set turns these into imbalances and shares over 1 and 5 minutes
(retail, which is sparse, also over 30 minutes and since the open).

Checks over all 50 names: in every bar off-exchange plus lit volume equals total volume and
their buy volumes add up to the Lee-Ready buy volume; retail volume never exceeds
off-exchange volume; the row count matches the signed bars exactly. Off-exchange prints are
35% to 63% of volume (TSLA and AMD highest), the retail estimate 6% to 26%.

| Features | IC Sep-Dec | Paired gain | t | Days better |
|---|---|---|---|---|
| E: D + flow split | 0.1518 | +0.0002 vs D | 5.8 | 79% |
| EX: E + cross-stock (incl. market retail imbalance) | **0.1522** | +0.0002 vs DX | 3.5 | 69% |

The split adds almost nothing on top of the trade-level columns, and what it adds is all in the
wide-spread names (+0.0007, t 9.8, better on 90% of days; zero in the other two terciles).
Feature by feature, the 1 minute imbalance:

| Flow | IC on its own |
|---|---|
| lit prints | **0.048** |
| odd lots | 0.047 |
| all prints (Lee-Ready, for comparison) | 0.042 |
| off-exchange prints | 0.018 |
| retail (sub-penny) | 0.006 |
| blocks | 0.000 |

The buying that forecasts the next minute is on the lit exchanges and in odd lots, the small
orders that algorithms slice into. Off-exchange flow forecasts much less, and the retail part
of it almost nothing at this horizon; BJZZ found retail flow predicts returns over days and
weeks, not seconds. Blocks carry no information about the next minute. So the lit and odd-lot
imbalances are a slightly cleaner version of the overall imbalance, but the model already has
most of it from `f_tl_*`.

## Is it worth anything to an execution desk?

`execution.py` is the US version of `cn_l2/backtest_execution.py`. It trades on the linear
test predictions, one decision per stock per minute, filled at the NBBO 5 s after the
decision (a bar of latency; the full spread is paid when crossing). Thresholds and K are
chosen on September and held fixed for October to December; the control is the same policy
on forecasts shuffled within each stock. Median half spread: 1.33 bps.

**1. Steered schedule against TWAP.** A parent order (one stock, buy or sell, over 30 minutes
or the whole session) is sent one child per minute by TWAP. The steered schedule sends up to
K children early when the forecast says the price is about to move against the order, and
holds back up to K when it says the price is coming its way. October to December:

| Forecast | Parent order | Saving vs TWAP (bps) | t | Days positive | Shuffled control |
|---|---|---|---|---|---|
| A (Arnav's features) | 30 min | +0.29 | 5.8 | 78% | -0.08 |
| D (A + trade-level) | 30 min | **+0.30** | 6.1 | 86% | -0.02 |
| DX (D + cross-stock) | 30 min | +0.29 | 5.9 | 84% | -0.07 |
| E (D + flow split) | 30 min | +0.31 | 6.2 | 81% | -0.07 |
| A | session | +0.21 | 1.9 | 66% | -0.22 |
| D | session | +0.21 | 1.8 | 63% | -0.08 |

So the 60 s forecast saves about 0.3 bps per 30 minute parent order against TWAP, a fifth of
the half spread, and the shuffled forecast saves nothing. The whole-session orders save less
and less reliably. The trade-level and flow split features do not move this: an IC gain of
+0.004 is too small to show up in a schedule.

**2. Rest or cross, per child.** Resting at the near touch for 60 s and crossing late if not
filled beats crossing now by 1.7 bps (strict fills: a print a full cent through the limit; 74%
filled) to 2.7 bps (touch fills; 90% filled). Letting the forecast decide when to cross now
never helps: on September the best gate was the strictest one tried (cross only when the
forecast beats 4 half spreads, which almost never happens), and at that gate the forecast and
shuffled versions are identical to always resting. A forecast of about 1 bp cannot pay for a
spread of 2.7 bps; it is worth something only when it is used to choose *when* inside a
schedule that crosses anyway.

Files: `results/execution_schedule.csv` (per month and pooled), `execution_passive.csv`,
`execution_choices.csv` and the September grid in `execution_schedule_validation_grid.csv`.

## Rushil's V10 inputs on the 1 min lane

Rushil's notebook (`WRDS_TAQ_L1_V10_Employer_Features_60s_Run_All.ipynb`, 12 stocks, January to
April 2024, GRU and ridge) tests Mr. Shi's three points with its own inputs: 5, 15 and 30 min
summaries of the quotes (OFI mean, consistency and gross size, spread, imbalance, return and
volatility) and 1, 5 and 15 min trade flow (volume and count imbalance, buy and sell
intensity, volume intensity, VWAP against the mid, classified share, LR/EMO disagreement). Its
quote part found nothing (April IC 0.022, 0.021 and 0.020 for the short, long price and long
flow sets); its trade part did not run because the WRDS query timed out.

`v10_features.py` builds the inputs h1m does not already have from the bars this lane pulled
(definitions in its docstring; the from-open return and session range are already in A), on
exactly the rows of `build.py`. `v10_evaluate.py` runs the test above on them: least squares,
January to August 2024 train, September to December test, 50 names, 84 days, 8.1 M rows. A and
D reproduce the numbers above exactly.

| Features | IC Sep-Dec | Paired gain | t | Days better |
|---|---|---|---|---|
| A: h1m as configured | 0.1472 | | | |
| AQ: A + V10 quote summaries | 0.1476 | +0.0003 vs A | 3.8 | 65% |
| AT: A + V10 trade flow | 0.1489 | +0.0017 vs A | 10.1 | 86% |
| AV: A + all V10 inputs | 0.1491 | +0.0019 vs A | 9.9 | 81% |
| D: A + trade-level signed columns | 0.1516 | +0.0044 vs A | 17.3 | 96% |
| DV: D + all V10 inputs | **0.1520** | +0.0005 vs D | 4.5 | 70% |

- The longer quote summaries add almost nothing, as in the notebook.
- The V10 trade-flow windows help (+0.0017), but less than the trade-level columns already
  here (+0.0044), and on top of them only +0.0005. That last bit is all in the widest-spread
  third of the names (+0.0014, t 8.1, 85% of days; zero in the other two).
- Strongest new inputs on their own: the 1 min Lee-Ready count imbalance (IC 0.050), the 1 min
  VWAP minus mid (-0.042: trades printing above the mid forecast a fall, the bounce) and the
  1 min OFI consistency (0.026). Longer windows are weaker in every family. With Lee-Ready
  every trade gets a sign, so the classified share and the no-trade flags are near-constant.

Files: `results/v10/` (`linear_ic.csv`, `paired.csv`, `breakdown.csv`, `single_feature_ic.csv`).

```bash
python $D/v10_features.py data/signed_flow_feat_split data/signed_flow_v10 3
python $D/v10_evaluate.py data/signed_flow_feat_split data/signed_flow_v10 data/signed_flow_v10_eval
```

## Reproducing

From the repo root, with `WRDS_USERNAME` in `.env` and `~/.pgpass` made once
(`python -c "import wrds; wrds.Connection()"`):

```bash
D=backend/hft_forecast/ml/horizons/h1m/signed_flow
PULL_ARGS=--signed bash $D/pull_parallel.sh
PULL_ARGS=--split bash $D/pull_parallel.sh
python $D/build.py data/signed_flow_feat_split 5 --split
python $D/evaluate.py data/signed_flow_feat_split data/signed_flow_eval
python $D/execution.py data/signed_flow_eval/predictions.parquet data/signed_flow_eval A D DX E EX
```

Without `--split` the build and evaluation skip the flow split and its sets (E, EX). The
walk-forward runs go on a GPU VM: `CONFIGS=baseline,signed VM_NAME=hftf-us-a bash
$D/vm/launch_us.sh` (it retries until a zone has an L4 or T4, uploads the results to
`gs://hftf-capstone-1109-taq/runs/` and powers the VM off).

The pull runs 5 workers with their own manifests and merges them into `sp_2024_5s`; quote and
trade months already cached are read from disk. The 2024 pull (quotes, trades and signed
trades for 50 names) is also in `gs://hftf-capstone-1109-taq/us/`, laid out as `data/` so the
manifest paths resolve: `gcloud storage rsync -r gs://hftf-capstone-1109-taq/us/ .`
