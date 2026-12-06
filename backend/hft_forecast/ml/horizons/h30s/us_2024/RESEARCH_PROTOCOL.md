| Parameter | Value |
| --- | --- |
| Protocol version | us-30s-2024-v1 |
| Market data | US equity WRDS TAQ Level 1 NBBO event data |
| Formal sample | 2024-01-01 to 2024-12-31 |
| Universe size | 40 stocks |
| Exchange time zone | America/New_York |
| Regular session | 09:30:00–16:00:00 |
| Early closes | 13:00:00 on 2024-07-03, 2024-11-29 and 2024-12-24 |
| Exchange holidays | 2024-01-01, 2024-01-15, 2024-02-19, 2024-03-29, 2024-05-27, 2024-06-19, 2024-07-04, 2024-09-02, 2024-11-28, 2024-12-25 |
| SIP timestamp resolution | 1 ns |
| Reference tick size | USD 0.01 |
| Feature and training grid | 5 seconds |
| Forecast horizon | 30 seconds |
| Reference price | Time-weighted midpoint |
| Entry and exit windows | (t, t + 7 s] and (t + 30 s, t + 37 s] |
| Target | Exit average midpoint / entry average midpoint − 1 |
| Maximum quote age | 5 seconds |
| Formal factor count | 70 |
| Ablation factor counts | A: 42 · B: 49 · C: 67 · D: 70 |
| Fold input mask | Finite, positive-variance features on eligible training rows |
| Missing values | Fold training mean on retained features |
| Scaling | Fold training mean and population standard deviation for Ridge, Elastic Net and TCN |
| Return lookbacks | 60, 120, 300, 600, 900 and 1800 seconds |
| Raw OFI lookback | 600 seconds |
| Normalized OFI lookbacks | 120, 600 and 1800 seconds |
| Realized volatility lookbacks | 300, 900 and 1800 seconds |
| Mean spread and mean imbalance lookbacks | 120, 600 and 1800 seconds |
| Quote intensity lookbacks | 60, 300 and 900 seconds |
| Directional flow consensus lookback | 300 seconds |
| Same-price depletion skew lookbacks | 120 and 600 seconds |
| Open-to-date factors | Midpoint log return, cumulative OFI and depth-normalized cumulative OFI |
| Validation schedule | 8 expanding, chronological walk-forward folds |
| Regression target scale | Basis points |
| Feature ablation model | Pooled Ridge |
| Regression model comparison | Pooled Ridge, Elastic Net, LightGBM and causal TCN |
| Baselines | Last completed 5-second return sign and order-book-imbalance-only Ridge |
| Seed | 73 |
| Candidate model selection | Minimum validation mean squared error |
| IC schedule | 40-second fixed session-open anchors |
| Primary IC | Pearson, equal-weighted across valid stocks within each day, then across days |
| Secondary single-factor IC | Spearman |
| Minimum pairs per stock-day IC | 5 |
| Newey–West settings | 5 Bartlett lags and at least 20 valid days |
| Direction classes | Down below −1 bp, neutral from −1 through +1 bp, up above +1 bp |
| Balanced accuracy reference | 1/3 |
| Prediction economics signal threshold | 1 bp |
| Execution latency | 100 ms |
| Executable quote condition | R |
| Execution price | As-of ask on buys and as-of bid on sells |
| Shares per stock position | 1 |
| Default round lot | 100 shares |
| Capital per stock | USD 10,000 |
| Overnight positions | Disabled |
| Liquidation buffer | 35 seconds before session close |
| Strategy A | Dynamic rebalancing every 5 seconds |
| Strategy B | Fixed holding of 30 seconds from the opening fill |
| Strategy C | Fixed holding of 30 seconds with a decision-time cost hurdle |
| Strategy A and B threshold grids | 0, 0.5, 1, 2, 3 and 5 bps |
| Strategy C add-on threshold grid | 0, 0.5, 1 and 2 bps |
| Threshold selection | Highest finite positive validation net Sharpe with positive net return and at least 20 completed round trips |
| Exact threshold tie | Higher threshold |
| Ineligible threshold grid | NO_TRADE |
| Annualization | 252 trading days |
| Additional execution fee | 0.5 bps per side |
| Section 31 covered sales | USD 8.00 per million through 2024-05-21 and USD 27.80 per million from 2024-05-22 |
| FINRA Trading Activity Fee | USD 0.000166 per covered share sold, capped at USD 8.30 per trade |
| Configured compute threads | 8 |
| Quote ingestion batch | 8 stocks |
| DuckDB memory limit | 8 GB |
| Exact tabular allocation cap | 55,000,000 rows |

| Model | Parameter | Value |
| --- | --- | --- |
| Ridge | Alpha grid | 300, 1000, 3000 |
| Elastic Net | (Alpha, L1 ratio) grid | (0.02, 0.3), (0.05, 0.7) |
| Elastic Net | Solver and cap | Cyclic coordinate descent, 5000 iterations, tolerance 1e−5 |
| Elastic Net | Nonzero coefficient tolerance | 1e−10 |
| LightGBM | Objective and metric | Regression, L2 |
| LightGBM | Learning rate, leaf count and minimum leaf observations | 0.035, 15, 30 |
| LightGBM | Feature fraction, maximum bins and L2 penalty | 0.9, 63, 5.0 |
| LightGBM | Maximum rounds and early stopping | 250 rounds, 20 rounds |
| LightGBM | Configured device | CPU |
| TCN | History tensor | 13 contiguous observations, 60 seconds from first to last |
| TCN | Channels, kernel and dilations | 32, 2, [1, 2, 4, 8] |
| TCN | Optimizer, learning rate and weight decay | AdamW, 0.001, 0.01 |
| TCN | Batch size, maximum epochs and patience | 1024, 12, 3 |
| TCN | Configured device | CPU |

| Fold | Training dates | Validation dates | Test dates |
| --- | --- | --- | --- |
| 01 | 2024-01-01 to 2024-03-31 | 2024-04-01 to 2024-04-30 | 2024-05-01 to 2024-05-31 |
| 02 | 2024-01-01 to 2024-04-30 | 2024-05-01 to 2024-05-31 | 2024-06-01 to 2024-06-30 |
| 03 | 2024-01-01 to 2024-05-31 | 2024-06-01 to 2024-06-30 | 2024-07-01 to 2024-07-31 |
| 04 | 2024-01-01 to 2024-06-30 | 2024-07-01 to 2024-07-31 | 2024-08-01 to 2024-08-31 |
| 05 | 2024-01-01 to 2024-07-31 | 2024-08-01 to 2024-08-31 | 2024-09-01 to 2024-09-30 |
| 06 | 2024-01-01 to 2024-08-31 | 2024-09-01 to 2024-09-30 | 2024-10-01 to 2024-10-31 |
| 07 | 2024-01-01 to 2024-09-30 | 2024-10-01 to 2024-10-31 | 2024-11-01 to 2024-11-30 |
| 08 | 2024-01-01 to 2024-10-31 | 2024-11-01 to 2024-11-30 | 2024-12-01 to 2024-12-31 |
