# Cost aware trading on frozen return forecasts

This is the completed historical 47-stock/H1 point-label study. For the current shared40,
full-2024 benchmark with forward midpoint windows and all-in costs, use
[SHARED_PROTOCOL.md](SHARED_PROTOCOL.md). Historical spread-only PnL below is not an
aligned result under the new protocol; do not relabel its saved forecasts.

`cost_aware.py` compares the requested cost-adjusted ranking, full-spread thresholds and
liquidity filters, plus an explicit inventory-aware incremental-cost threshold control.
It is a separate research replay; shared labels, CV, strategies and the engine are unchanged.

The [English research report](research/cost_aware/README.md) contains all 13 rules,
chronological validation, aggregate CSVs, figures and portable reproduction commands.
The [protocol](research/cost_aware/PROTOCOL.md) is an English translation of the experiment
specification recorded before the original cost results were generated.

The completed local real-data study used 47 stocks and 84 H1 evaluation dates. Because the
original model run files were unavailable, the independent Ridge return head was reproduced
from `config_taq_lag1.yaml`. It is not a replay of the group's MLP or GRU forecasts.

The reproduced old metric gave gross pair return 0.1684 bps/5min and decision-spread proxy
8.0277 bps/5min on the legacy test mask. The new fixed-capital, net-order replay gave mean
net -201.771 bps/day for the original rule and -59.324 bps/day for cost-adjusted ranking.
These different units and gross-notional conventions must not be mixed.

The standard k=1.5 threshold had a small positive full-period mean, +0.227 bps/day, but its
95% day-block interval included zero and its final-20-session mean was negative. Its average
gross exposure was only 0.273% of reference capital. This is not confirmed profitability.

## Inputs and execution

The prediction Parquet needs unique `timestamp,instrument_id` keys, `y_hat_logret`, `fold`,
and an audited `training_label_end_max` earlier than every prediction. Forecasts are point
converted from log units to simple bps with `10000*expm1(y_hat_logret)`. Do not pass QI values
or direction probabilities as expected returns. The current research entry point deliberately
requires the pre-specified 84 evaluation dates; changing the research sample needs a new protocol.

The quote directory holds canonical `<symbol>.parquet` files with UTC minute-end timestamps,
bid, ask and midpoint. Complete 1-minute session grids are required. Bar midpoints must agree
with bid/ask. No minute interpolation or future filling is performed.

```bash
python -m hft_forecast.ml.horizons.h5m.cost_aware \
  --predictions /path/to/frozen/predictions.parquet \
  --quotes /path/to/taq_nbbo_bars \
  --out /path/to/new/empty/results
```

Decide at t, fill at t+1, expire at t+6. New sleeves use 1/5 of reference capital. Share
quantities are fixed at the decision midpoint. Five sleeves overlap; the executable net
share change is charged half the observed fill spread, buying at ask and selling at bid.
Holding unchanged inventory is free; reversing pays the full quantity change. Expiry and
new entry are netted. Every day starts and ends flat. No fees, impact, borrowing or capacity
constraints are included, and no compounded or annualized performance is claimed.

## Fixed selection rules

- Original: top/bottom floor(N*10%), two 50% side budgets.
- Cost-adjusted: long edge `mu-cost`, short edge `-mu-cost`; disjoint joint assignment with
  unchanged side counts. Negative expected edges are retained to isolate ranking changes.
- Covers cost: positive directional edge only; unfilled slots stay cash.
- Liquidity: lowest current-spread 50%/25%, then tails of the filtered pool. With 47 names,
  side counts become 4/2/1. Concentration and turnover differ and are reported.
- Standard threshold: `abs(mu)>k*FULL spread`, k=0.5/1/1.5/2; no rescaling of unfilled slots.
- Incremental control: estimate the extra entry fee versus letting the known expiry close,
  then add the new sleeve's exit fee proxy, all using current quotes. A roll may cost less
  than opening from flat, but all actual net orders still pay their observed spread.

The minimum filtered pool is 10. Selective rules may have one-sided exposure; they are not
silently forced back to dollar neutrality or renormalized to full investment.

## Output definitions

`strategy_summary.csv` reports mean daily fixed-reference-capital gross PnL, observed spread
cost and net PnL, activity, exposure and turnover for all/earlier64/final20 sessions.
`daily_portfolio.csv` and `minute_ledger/` retain the cash-ledger audit. Every run verifies
zero final inventory and exact net=gross-cost reconciliation.

`five_minute_summary.csv` treats each decision as an independent gross-budget-1 opportunity,
including unused cash slots; it does not net positions across vintages. This is neither the
daily portfolio result nor a conditional return per executed trade.

Intervals use 2,000 circular five-session-block bootstrap draws with shared indices, seed 42.
The summary also includes paired changes versus original and simultaneous bands across the
12 nonbaseline rules. The final 20 sessions are a pre-specified chronological check, not a
new untouched H2 holdout. See the delivered `PROTOCOL.md` for the full settings and limits.
