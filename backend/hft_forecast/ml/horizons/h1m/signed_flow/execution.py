"""Is the 60 s forecast worth anything to an execution desk? US version of cn_l2/backtest_execution.py.

Trades on the test predictions ``evaluate.py`` writes (one per stock every 60 s, September to
December 2024). Every decision at time t is filled at the NBBO in force 5 s later (the end of
the next 5 s bar), so there is a bar of latency and the full spread is paid when crossing.

1. Steered schedule against TWAP. A parent order (buy or sell, one stock, a whole session or
   a 30 minute window) is cut into one child per minute. TWAP sends one child every minute.
   The steered schedule sends up to K extra children now when the forecast says the price is
   about to move against the order, and holds back up to K when it says the price is about to
   come towards it; it always finishes on time. Saving is in bps of the TWAP price, both
   schedules crossing the spread.
2. Rest or cross, per child. Crossing now pays the far touch. Resting joins the near touch
   for 60 s and, if not filled, crosses at the far touch then. Filled when a print in the next
   60 s traded a full cent through the limit (strict: sub-penny off-exchange prints just
   past it do not count) or reached it (touch); the truth is in between.
   The forecast-switched policy crosses now only when the forecast says waiting is expensive.

The threshold and K are chosen on September and then held fixed for October to December. The
schedule's threshold is a quantile of |forecast|; for rest or cross it is either a quantile or
a multiple of the half spread (cross now only when the forecast move beats that much of the
spread), whichever did better on September. The control is the same policy run on the forecasts shuffled within
each stock: what is left there is the schedule mechanics, not the forecast.

Usage (repo root): python execution.py PREDICTIONS_PARQUET OUT_DIR [SET ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from hft_forecast.core import columns as C
from hft_forecast.data.manifest import Manifest
from hft_forecast.ml.datasets import load_bars

MANIFEST = Manifest.load(Path("data/manifests"), "sp_2024_5s")
LAG = pl.duration(seconds=5)
QUANTILES = (0.0, 0.5, 0.8, 0.9)
KS = (1, 2, 4, 8, 16, 32)
SPREAD_MULTIPLES = (0.5, 1.0, 2.0, 4.0)
HORIZONS = {"session": None, "30 min": 30}
VAL_MONTH = 9
TICK = 0.01


def market(sym: str, times: pl.DataFrame) -> pl.DataFrame:
    """For each decision time: the NBBO 5 s and 65 s later, and the trade range in between."""
    q = (load_bars(MANIFEST, sym).select(C.TIMESTAMP, "bid", "ask")
         .filter(pl.col(C.TIMESTAMP) >= times[C.TIMESTAMP].min()).collect().sort(C.TIMESTAMP))
    t = (load_bars(MANIFEST, sym, "taq_trade_bars").select(C.TIMESTAMP, "low", "high")
         .filter(pl.col(C.TIMESTAMP) >= times[C.TIMESTAMP].min()).collect())
    base = times.with_columns((pl.col(C.TIMESTAMP) + LAG).alias("t5"),
                              (pl.col(C.TIMESTAMP) + pl.duration(seconds=65)).alias("t65")).sort("t5")
    now = base.join_asof(q.rename({C.TIMESTAMP: "t5"}), on="t5", strategy="backward",
                         tolerance="5s")
    later = now.sort("t65").join_asof(q.rename({C.TIMESTAMP: "t65", "bid": "bid65", "ask": "ask65"}),
                                      on="t65", strategy="backward", tolerance="5s")
    off = pl.DataFrame({"k": list(range(10, 70, 5))}, schema={"k": pl.Int64})
    rng = (base.select(C.TIMESTAMP).join(off, how="cross")
           .with_columns((pl.col(C.TIMESTAMP) + pl.duration(seconds=pl.col("k"))).alias("tb"))
           .join(t.rename({C.TIMESTAMP: "tb"}), on="tb", how="left")
           .group_by(C.TIMESTAMP).agg(pl.col("low").min().alias("lo"), pl.col("high").max().alias("hi")))
    return later.join(rng, on=C.TIMESTAMP, how="left").drop("t5", "t65")


def load(path: Path, sets: list[str]) -> pd.DataFrame:
    p = pl.read_parquet(path)
    et = pl.col(C.TIMESTAMP).dt.convert_time_zone("America/New_York")
    p = p.filter(et.dt.second() == 0).with_columns(
        (et.dt.hour().cast(pl.Int32) * 60 + et.dt.minute().cast(pl.Int32)).alias("minute"),
        pl.col("date").dt.month().alias("month"))
    frames = []
    for sym in p[C.INSTRUMENT].unique().sort().to_list():
        s = p.filter(pl.col(C.INSTRUMENT) == sym)
        frames.append(market(sym, s.select(C.TIMESTAMP)).join(s, on=C.TIMESTAMP))
        print(f"  {sym} {len(s)} decisions", flush=True)
    df = pl.concat(frames).to_pandas()
    ok = (df.bid > 0) & (df.ask >= df.bid) & ((df.ask - df.bid) / df.bid < 0.01)
    df = df[ok].sort_values([C.INSTRUMENT, "date", C.TIMESTAMP]).reset_index(drop=True)
    df["mid"] = (df.bid + df.ask) / 2
    keep = ["instrument_id", "date", "month", "minute", "bid", "ask", "mid", "bid65", "ask65",
            "lo", "hi", *[f"pred_{s}" for s in sets]]
    return df[keep]


# ---------------------------------------------------------------- 1. steered schedule
def orders(df: pd.DataFrame, window: int | None) -> np.ndarray:
    """An order id per row: one per stock and session, or per stock, session and window."""
    key = df.instrument_id.astype(str) + df.date.astype(str)
    if window is not None:
        key = key + ((df.minute - 570) // window).astype(str)
    return pd.factorize(key)[0]


def schedule(df: pd.DataFrame, oid: np.ndarray, pred: np.ndarray, thr: float, k: int) -> pd.DataFrame:
    """Saving (bps) of the steered schedule against TWAP, per parent order and side.

    Children are cumulative: after slice i the order has done max over j <= i of the target
    i + 1, shifted K ahead (forecast against us) or K behind (forecast for us), so the
    schedule never sells back and the last slice completes it.
    """
    start = np.r_[0, np.flatnonzero(np.diff(oid)) + 1]
    n = np.diff(np.r_[start, len(oid)])
    size = np.repeat(n, n)
    i = np.arange(len(oid)) - np.repeat(start, n)
    last = i == size - 1
    out = {}
    for side, s, price in (("buy", 1.0, df.ask.to_numpy()), ("sell", -1.0, df.bid.to_numpy())):
        shift = np.where(s * pred > thr, k, np.where(s * pred < -thr, -k, 0))
        g = np.clip(i + 1 + shift, 0, size)
        g[last] = size[last]
        offset = np.repeat(np.cumsum(np.r_[0, n[:-1] + 1]), n)  # keeps cummax inside an order
        cum = np.maximum.accumulate(g + offset) - offset
        q = np.diff(np.r_[0, cum]); q[start] = cum[start]
        cost = np.add.reduceat(q * price, start) / n
        twap = np.add.reduceat(price, start) / n
        out[side] = 1e4 * s * (twap - cost) / twap
    first = df.iloc[start]
    return pd.concat([pd.DataFrame({"date": first.date.to_numpy(), "month": first.month.to_numpy(),
                                    "side": side, "slices": n, "saving_bps": v})
                      for side, v in out.items()])


def summarize_schedule(r: pd.DataFrame) -> dict:
    r = r[r.slices >= 10]
    x = r.saving_bps
    daily = r.groupby("date").saving_bps.mean()
    return {"parent_orders": len(x), "saving_bps": x.mean(), "saving_t": x.mean() / (x.std() / np.sqrt(len(x))),
            "orders_positive": (x > 0).mean(), "days_positive": (daily > 0).mean(), "days": len(daily)}


# ---------------------------------------------------------------- 2. rest or cross
def passive(df: pd.DataFrame, pred: np.ndarray, thr: float | np.ndarray | None, rule: str) -> dict:
    """Saving (bps of mid) per child against crossing now; thr None means always rest."""
    sav, fills, crosses = [], [], []
    for s in (1.0, -1.0):
        take_now = np.where(s > 0, df.ask, df.bid)
        limit = np.where(s > 0, df.bid, df.ask)
        late = np.where(s > 0, df.ask65, df.bid65)
        lo, hi = df.lo.to_numpy(), df.hi.to_numpy()
        if rule == "trade-through":
            filled = (lo <= limit - TICK + 1e-9) if s > 0 else (hi >= limit + TICK - 1e-9)
        else:
            filled = (lo <= limit + 1e-9) if s > 0 else (hi >= limit - 1e-9)
        cross = np.zeros(len(df), bool) if thr is None else (s * pred > thr)
        price = np.where(cross, take_now, np.where(filled, limit, late))
        sav.append(1e4 * s * (take_now - price) / df.mid.to_numpy())
        fills.append(filled & ~cross); crosses.append(cross)
    sav, fill, cross = np.concatenate(sav), np.concatenate(fills), np.concatenate(crosses)
    return {"orders": len(sav), "saving_bps": sav.mean(), "saving_t": sav.mean() / (sav.std() / np.sqrt(len(sav))),
            "share_crossed_now": cross.mean(), "share_filled_passive": fill.mean(),
            "share_crossed_late": 1 - cross.mean() - fill.mean()}


def main() -> None:
    path, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    sets = sys.argv[3:] or ["A", "D", "DX"]
    cache = out / "decisions.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        df = load(path, sets); df.to_parquet(cache)
    print(f"{len(df)} decisions, {df.instrument_id.nunique()} stocks, {df.date.nunique()} days; "
          f"median half spread {1e4 * ((df.ask - df.bid) / 2 / df.mid).median():.2f} bps", flush=True)
    rng = np.random.default_rng(0)
    months = sorted(df.month.unique())
    val = (df.month == VAL_MONTH).to_numpy()
    sched, sgrid, pas, chosen = [], [], [], []
    oids = {h: orders(df, w) for h, w in HORIZONS.items()}
    pas_ok = df[["bid65", "ask65", "lo", "hi"]].notna().all(axis=1).to_numpy()
    for key in sets:
        pred = df[f"pred_{key}"].to_numpy()
        shuf = df.groupby("instrument_id")[f"pred_{key}"].transform(lambda x: rng.permutation(x.to_numpy())).to_numpy()
        qs = {q: float(np.quantile(np.abs(pred[val]), q)) for q in QUANTILES}
        for h in HORIZONS:
            oid = oids[h]
            grid = {}
            for q in QUANTILES:
                for k in KS:
                    r = schedule(df, oid, pred, qs[q], k)
                    grid[(q, k)] = summarize_schedule(r[r.month == VAL_MONTH])
                    sgrid.append({"set": key, "parent": h, "quantile": q, "threshold_bps": qs[q], "K": k,
                                  **grid[(q, k)]})
            qb, kb = max(grid, key=lambda g: grid[g]["saving_bps"])
            chosen.append({"set": key, "policy": f"schedule, {h}", "gate": f"quantile {qb} ({qs[qb]:.2f} bps)", "K": kb})
            real, rand = schedule(df, oid, pred, qs[qb], kb), schedule(df, oid, shuf, qs[qb], kb)
            for m in [*months, "Oct-Dec"]:
                pick = (real.month > VAL_MONTH) if m == "Oct-Dec" else (real.month == m)
                pick0 = (rand.month > VAL_MONTH) if m == "Oct-Dec" else (rand.month == m)
                s, s0 = summarize_schedule(real[pick]), summarize_schedule(rand[pick0])
                sched.append({"set": key, "parent": h, "month": m,
                              "role": "validation" if m == VAL_MONTH else "pooled test" if m == "Oct-Dec" else "test",
                              **s, "random_saving_bps": s0["saving_bps"], "random_saving_t": s0["saving_t"]})
            t = [r for r in sched[-len(months) - 1:] if r["role"] == "test"]
            print(f"{key} schedule {h:8s} (q {qb}, K {kb}): Oct-Dec "
                  + " ".join(f"{r['month']}: {r['saving_bps']:+.3f} (rand {r['random_saving_bps']:+.3f})" for r in t), flush=True)
        sub = df[pas_ok]; p_ok, s_ok = pred[pas_ok], shuf[pas_ok]
        vsub = (sub.month == VAL_MONTH).to_numpy()
        half = (1e4 * (sub.ask - sub.bid) / 2 / sub.mid).to_numpy()
        gates = {f"quantile {q}": np.full(len(sub), qs[q]) for q in QUANTILES}
        gates |= {f"{m} x half spread": m * half for m in SPREAD_MULTIPLES}
        for rule in ("trade-through", "touch"):
            pv = {g: passive(sub[vsub], p_ok[vsub], thr[vsub], rule)["saving_bps"] for g, thr in gates.items()}
            gb = max(pv, key=pv.get)
            chosen.append({"set": key, "policy": f"rest or cross, {rule}", "gate": gb, "K": None,
                           **{f"validation {g}": v for g, v in pv.items()}})
            for m in [*months, "Oct-Dec"]:
                mm = ((sub.month > VAL_MONTH) if m == "Oct-Dec" else (sub.month == m)).to_numpy()
                for label, pr, thr in (("always rest", p_ok, None), ("forecast-switched", p_ok, gates[gb]),
                                       ("random-switched", s_ok, gates[gb])):
                    pas.append({"set": key, "fill_rule": rule, "month": m, "gate": gb,
                                "role": "validation" if m == VAL_MONTH else "pooled test" if m == "Oct-Dec" else "test",
                                "policy": label,
                                **passive(sub[mm], pr[mm], None if thr is None else thr[mm], rule)})
            f = pd.DataFrame([r for r in pas if r["set"] == key and r["fill_rule"] == rule and r["role"] == "test"])
            print(f"{key} rest or cross {rule} ({gb}): Oct-Dec mean "
                  + " ".join(f"{pol} {g.saving_bps.mean():+.3f}" for pol, g in f.groupby("policy", sort=False)), flush=True)
    pd.DataFrame(chosen).round(4).to_csv(out / "execution_choices.csv", index=False)
    pd.DataFrame(sgrid).round(4).to_csv(out / "execution_schedule_validation_grid.csv", index=False)
    pd.DataFrame(sched).round(4).to_csv(out / "execution_schedule.csv", index=False)
    pd.DataFrame(pas).round(4).to_csv(out / "execution_passive.csv", index=False)


if __name__ == "__main__":
    main()
