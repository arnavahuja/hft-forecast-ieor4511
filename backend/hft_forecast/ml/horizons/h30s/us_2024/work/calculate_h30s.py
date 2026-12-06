import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
SOURCE = ROOT / "outputs"
NS = 1_000_000_000
STEP = 5 * NS
OPEN = (9 * 3600 + 30 * 60) * NS
EARLY_CLOSES = {"20240703", "20241129", "20241224"}
REFERENCE = Path(__file__).resolve().with_name("factor_reference.json")
FACTORS = [r for r in json.loads(REFERENCE.read_text())["Factors"][1:] if r[0]]
NAMES = [r[0] for r in FACTORS]


def bar_quotes(t, bid, ask, bid_size, ask_size, end):
    edges = np.arange(0, end + STEP, STEP, dtype=np.int64)
    at = np.searchsorted(t, edges, side="right")
    n = np.diff(at)
    n[0] += at[0]
    last = at[1:] - 1
    missing = last < 0
    safe = last.clip(min=0)
    quote = np.vstack([x[safe] for x in (bid, ask, bid_size, ask_size)]).astype(np.float64)
    quote[:, missing] = np.nan
    mid = np.round((bid + ask) * 0.5, 9)
    entering = np.where(at[:-1] > 0, mid[np.maximum(at[:-1] - 1, 0)], np.nan)
    high, low = entering.copy(), entering.copy()
    starts = np.r_[0, at[1:-1]]
    occupied = n > 0
    high[occupied] = np.fmax(high[occupied], np.maximum.reduceat(mid, starts[occupied]))
    low[occupied] = np.fmin(low[occupied], np.minimum.reduceat(mid, starts[occupied]))
    cumulative = np.r_[0., np.cumsum(np.diff(t) / NS * mid[:-1])]
    prior = (at - 1).clip(min=0)
    integral = np.where(at > 0, cumulative[prior] + (edges - t[prior]) / NS * mid[prior], 0.)
    observed_seconds = np.diff(((edges - t[0]).clip(min=0)) / NS)
    twap = div(np.diff(integral), observed_seconds)
    twap = np.where((high == low) & np.isfinite(twap), high, twap)
    return quote, n, high, low, twap


def div(x, y):
    return np.divide(x, y, out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan),
                     where=np.isfinite(y) & (y != 0))


def lag(x, bars):
    result = np.full(len(x), np.nan)
    result[bars:] = x[:-bars]
    return result


def rolling(values, window, kind, partial=False):
    interval = pd.Series(values, copy=False).rolling(window, min_periods=1 if partial else window)
    return getattr(interval, kind)().to_numpy()


def baseline_features(quote, n, high, low, twap, *, tick=.01):
    bid, ask, qb, qa = quote
    mid = np.round((ask + bid) * 0.5, 9)
    log_mid = np.log(mid)
    ret = log_mid - lag(log_mid, 1)
    spread = np.round(ask - bid, 8)
    depth = (qb + qa) * 0.5
    imbalance = div(qb - qa, qb + qa)
    microprice_delta = imbalance * spread * 0.5
    pb, pa, pqb, pqa = [lag(a, 1) for a in (bid, ask, qb, qa)]
    ofi = np.where(bid >= pb, qb, 0) - np.where(bid <= pb, pqb, 0)
    ofi -= np.where(ask <= pa, qa, 0) - np.where(ask >= pa, pqa, 0)
    ofi[~np.isfinite(bid + pb)] = np.nan
    one_tick = rolling(np.where(np.isfinite(spread), (spread / tick) < 1.5, np.nan), 60, "mean", True)
    features = {
        **{f"f_logret_{w}": log_mid - lag(log_mid, w) for w in (1, 5, 10)},
        "f_spread_bps": div(spread, mid) * 10_000,
        "f_imbalance": imbalance,
        "f_microprice_bps": div(microprice_delta, mid) * 10_000,
        "f_log_quotes": np.log1p(n),
        "f_is_stale": ((n == 0) & np.isfinite(mid)).astype(np.float64),
        "f_seconds_since_open": 5 * np.arange(1, len(n) + 1),
        "f_vol_20": rolling(ret, 20, "std"),
        "f_vol_100": rolling(ret, 100, "std"),
        "f_vol_coarse_completed": lag(rolling(ret, 12, "std"), 12),
        **{f"f_ofi_{w}": div(rolling(ofi, w, "sum", True), rolling(depth, w, "mean", True))
           for w in (1, 2, 6, 12, 60)},
        **{f"f_imb_mean_{w}": rolling(imbalance, w, "mean", True) for w in (6, 12, 60)},
        **{f"f_imb_change_{w}": imbalance - lag(imbalance, w) for w in (1, 6)},
        "f_spread_ticks": spread / tick,
        "f_one_tick_share": one_tick,
        "f_tick_bps": div(10_000*tick, mid),
        "f_imb_x_one_tick": imbalance * one_tick,
        "f_microprice_ticks": microprice_delta / tick,
        "f_twap_dev_bps": div(mid - twap, mid) * 10_000,
        "f_range_bps": div(high - low, mid) * 10_000,
        "f_quotes_rel": div(n, rolling(n, 60, "mean", True)),
    }
    assert set(features) == set(NAMES)
    return features, log_mid


def calculate_factors(quote, n, high, low, twap):
    features, log_mid = baseline_features(quote, n, high, low, twap)
    return np.stack([features[name][:-6] for name in NAMES]), log_mid[6:] - log_mid[:-6]


def session_moments(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    n = valid.sum(axis=1)
    x_mean = np.where(valid, x, 0).sum(axis=1) / n.clip(min=1)
    y_mean = np.where(valid, y, 0).sum(axis=1) / n.clip(min=1)
    dx = np.where(valid, x - x_mean[:, None], 0)
    dy = np.where(valid, y - y_mean[:, None], 0)
    xx = np.einsum("ij,ij->i", dx, dx)
    yy = np.einsum("ij,ij->i", dy, dy)
    xy = np.einsum("ij,ij->i", dx, dy)
    x_varies = np.max(np.where(valid, x, -np.inf), axis=1) > np.min(np.where(valid, x, np.inf), axis=1)
    y_varies = np.max(np.where(valid, y, -np.inf), axis=1) > np.min(np.where(valid, y, np.inf), axis=1)
    ic = np.where(x_varies & y_varies, div(xy, np.sqrt(xx * yy)), np.nan)
    return np.stack([n, x_mean, y_mean, xx, yy, xy]), ic


def combine(a, b):
    n1, mx1, my1, xx1, yy1, xy1 = a
    n2, mx2, my2, xx2, yy2, xy2 = b
    n = n1 + n2
    den = n.clip(min=1)
    w = n2 / den
    cov_weight = n1 * w
    dx, dy = mx2 - mx1, my2 - my1
    return np.stack([n, mx1 + dx*w, my1 + dy*w, xx1 + xx2 + dx*dx*cov_weight,
                     yy1 + yy2 + dy*dy*cov_weight, xy1 + xy2 + dx*dy*cov_weight])


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def scan_day(conn, file, pairs, end):
    # CASE keeps the scan in file order and resolves both root and suffix to PERMNO.
    conditions = " ".join(f"WHEN ({literal(root)}, {literal(suffix)}) THEN {permno}"
                          for (root, suffix), permno in pairs.items())
    upper = "13:00:00" if end < 23_400 * NS else "16:00:00"
    return conn.execute(f"""
        select cast(case (trim(sym_root), coalesce(trim(sym_suffix), ''))
                    {conditions} else -1 end as integer) as permno,
            epoch_us(time_m) * 1000 + coalesce(time_m_nano, 0) - {OPEN} as t,
            coalesce(qu_seqnum, 0) as seq,
            cast(best_bid as double) as bid, cast(best_ask as double) as ask,
            best_bidsiz as bid_size, best_asksiz as ask_size
        from read_parquet(?)
        where time_m between time '09:30:00' and time '{upper}'
          and best_bid > 0 and best_ask >= best_bid and best_bidsiz > 0 and best_asksiz > 0
        """, [str(file)]).fetchnumpy()


def process_day(conn, file, pairs, day):
    end = (12_600 if day in EARLY_CLOSES else 23_400) * NS
    from_scan = scan_day(conn, file, pairs, end)
    keys = from_scan["permno"]
    cuts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    if len(cuts) > 31:
        order = np.argsort(keys, kind="stable")
        from_scan = {k: v[order] for k, v in from_scan.items()}
        keys = from_scan["permno"]
        cuts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    assert set(keys[cuts[:-1]]) == set(pairs.values()), day
    assert len(cuts) == 31, day
    pooled = np.zeros((6, len(NAMES)))
    ic_sum, ic_count = np.zeros(len(NAMES)), np.zeros(len(NAMES), dtype=np.int64)
    updates = 0
    for first, stop in zip(cuts[:-1], cuts[1:]):
        t, seq, *prices = [from_scan[k][first:stop] for k in ("t", "seq", "bid", "ask", "bid_size", "ask_size")]
        if np.any((t[1:] < t[:-1]) | ((t[1:] == t[:-1]) & (seq[1:] < seq[:-1]))):
            order = np.lexsort((seq, t))
            t = t[order]
            prices = [v[order] for v in prices]
        active = (t >= 0) & (t <= end)
        t, prices = t[active], [v[active] for v in prices]
        assert len(t) > 0, day
        quotes = bar_quotes(t, *prices, end)
        assert quotes[1].sum() == len(t), day
        assert np.all(quotes[0][1, np.isfinite(quotes[0][0])] >= quotes[0][0, np.isfinite(quotes[0][0])])
        x, y = calculate_factors(*quotes)
        moments, ic = session_moments(x, y)
        pooled = combine(pooled, moments)
        ic_count += np.isfinite(ic)
        ic_sum += np.where(np.isfinite(ic), ic, 0)
        updates += len(t)
    return dict(pooled=pooled.tolist(), ic_sum=ic_sum.tolist(), ic_count=ic_count.tolist(), updates=updates)


def main():
    with (SOURCE / "daily_taq_symbols.csv").open(newline="") as source:
        pairs = defaultdict(dict)
        for r in csv.DictReader(source):
            pairs[r["date"].replace("-", "")][r["sym_root"], r["sym_suffix"]] = int(r["permno"])
    files = sorted(SOURCE.glob("2024-*/nbbom_*.parquet"))
    assert len(files) == len(pairs) == 252
    conn = duckdb.connect(config={"threads": 3, "preserve_insertion_order": True})
    daily = WORK / "h30s_daily_final"
    daily.mkdir(exist_ok=True)
    max_days = int(os.environ.get("H30S_MAX_DAYS", "252"))
    days = []
    for ix, file in enumerate(files[:max_days], start=1):
        day = file.stem.rsplit("_", 1)[1]
        checkpoint = daily / f"{day}.json"
        if checkpoint.exists():
            result = json.loads(checkpoint.read_text())
        else:
            start = perf_counter()
            result = process_day(conn, file, pairs[day], day)
            temp = checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps(result, allow_nan=False))
            temp.replace(checkpoint)
            if ix <= 3 or ix % 10 == 0 or ix == max_days:
                print(f"{ix}/{max_days} {day}: {result['updates']:,} valid updates in {perf_counter()-start:.1f}s", flush=True)
        days.append(result)
    pooled = np.zeros((6, len(NAMES)))
    for result in days:
        pooled = combine(pooled, result["pooled"])
    n, _, _, xx, yy, xy = pooled
    ic_count = np.sum([d["ic_count"] for d in days], axis=0)
    average = div(np.sum([d["ic_sum"] for d in days], axis=0), ic_count)
    total = div(xy, np.sqrt(xx*yy))
    results = dict(day_count=len(days), updates=sum(d["updates"] for d in days),
                   factors=[dict(name=name, ic=ic, session_ic=avg, n=int(count), sessions=int(k))
                            for name, ic, avg, count, k in zip(NAMES, total, average, n, ic_count)])
    (WORK / "h30s_results.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
