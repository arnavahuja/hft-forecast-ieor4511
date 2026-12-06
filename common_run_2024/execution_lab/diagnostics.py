"""Why did (or didn't) each model trade? Forecast size against the cost hurdle, by stock and by hour.

    python diagnostics.py SWEEP_DIR OUT_DIR

Reads replay_all.py --sweep output: decisions.parquet (every decision at the default costs: forecast, spread +
fees + buffer hurdle, action) and trades.csv (fills) of each main model's default_lat10 folder. Writes:

  gate.csv       per model: decisions, how many forecasts beat the hurdle, forecast and hurdle percentiles
  by_symbol.csv  the same per stock, plus fills and gross / net P&L from the fills
  by_hour.csv    the same per hour of the trading day (ET)
  latency.csv    the sweep: fills and P&L at 0 ms, 10 ms, 5 s and 10 s, both cost settings

A forecast "passes" when |forecast| > hurdle. A pass can still be skipped if the name already has a position
or an open order, so passes >= entries.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import lab


def stats(d):
    f, h = d.prediction_bps.abs(), d.hurdle_bps
    ratio = f / h
    return pd.Series({"decisions": len(d), "passes": int((f > h).sum()),
                      "pass_pct": 100 * (f > h).mean(), "entries": int((d.action != "HOLD").sum()),
                      "median_abs_forecast_bps": f.median(), "p99_abs_forecast_bps": f.quantile(0.99),
                      "median_hurdle_bps": h.median(), "median_forecast_to_hurdle": ratio.median(),
                      "p99_forecast_to_hurdle": ratio.quantile(0.99)})


def entry_hour(fills):
    """Give every fill the ET hour its trade was entered, so a trade that closes in the next hour counts once."""
    f = fills.assign(ts=pd.to_datetime(fills.timestamp, utc=True)).sort_values(["day", "symbol", "ts", "id"])
    before = f.groupby(["day", "symbol"]).qty.cumsum() - f.qty
    f["trade"] = (before == 0).astype(int).groupby([f.day, f.symbol]).cumsum()
    first = f.groupby(["day", "symbol", "trade"]).ts.transform("min")
    return f.assign(hour=first.dt.tz_convert("America/New_York").dt.hour).drop(columns="ts")


def pnl(fills, by):
    if not len(fills):
        return pd.DataFrame(columns=["fills", "gross_pnl", "net_pnl"])
    f = fills.assign(cash=-fills.qty * fills.price - fills.fee, gross=-fills.qty * fills.mid)
    g = f.groupby(by)
    return pd.DataFrame({"fills": g.size(), "gross_pnl": g.gross.sum(), "net_pnl": g.cash.sum()})


def main(sweep, out):
    sweep, out = Path(sweep), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gate, by_symbol, by_hour = [], [], []
    for horizon, models in lab.MAIN.items():
        for model in models:
            sub = sweep / lab.folder(horizon, model, "default_lat10")
            if not (sub / "decisions.parquet").exists():
                continue
            label = lab.MODELS[horizon][model]
            d = pd.read_parquet(sub / "decisions.parquet")
            d["hour"] = pd.to_datetime(d.timestamp, utc=True).dt.tz_convert("America/New_York").dt.hour
            fills = pd.read_csv(sub / "trades.csv") if (sub / "trades.csv").stat().st_size > 1 else pd.DataFrame()
            if len(fills):
                fills = entry_hour(fills)
            key = {"horizon": horizon, "model": label}
            gate.append({**key, **stats(d)})
            for col, rows in (("symbol", by_symbol), ("hour", by_hour)):
                s = d.groupby(col).apply(stats, include_groups=False)
                s = s.join(pnl(fills, col)).astype(float).fillna({"fills": 0, "gross_pnl": 0.0, "net_pnl": 0.0})
                rows.append(s.reset_index().assign(**key))
    lead = ["horizon", "model"]
    pd.DataFrame(gate).round(4).to_csv(out / "gate.csv", index=False)
    for name, rows in (("by_symbol", by_symbol), ("by_hour", by_hour)):
        t = pd.concat(rows)
        t[lead + [c for c in t.columns if c not in lead]].round(4).to_csv(out / f"{name}.csv", index=False)
    s = pd.read_csv(sweep / "summary.csv")
    s["costs"] = np.where(s.setting.str.startswith("no_fees"), "no fees, no buffer", "default costs")
    s[["horizon", "model", "costs", "latency_ms", "fills", "gross_pnl", "fees", "execution_cost", "net_pnl"]].round(2) \
        .to_csv(out / "latency.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(gate).round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
