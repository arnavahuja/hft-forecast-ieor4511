"""Do the V10 notebook's extra inputs help the 1 min forecast? Same test as evaluate.py.

Least squares on clipped, standardized features (target: 60 s forward log return on mid_twap,
in bps, clipped at +/-100), fit on January to August 2024 and scored on September to December,
on the rows evaluate.py uses (finite in every build.py column) that are also finite in every
V10 column. IC is Spearman over all stocks and times of a day, averaged over days; the paired
tests are on the per-day difference. The normal equations are summed in chunks so the 50-name
year fits in memory.

Sets: A (the h1m features as configured), D (A plus the trade-level columns), and each with
the V10 quote summaries (Q), the V10 trade-flow windows (T) or both (V).

Writes linear_ic.csv, paired.csv, breakdown.csv and single_feature_ic.csv to OUT_DIR.

Usage (from the repo root): python v10_evaluate.py FEAT_DIR V10_DIR OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

FEAT, V10, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["instrument_id", "timestamp"]
CHUNK = 400_000

parts = []
for p in sorted(FEAT.glob("*.parquet")):
    a = pl.read_parquet(p)
    a = a.drop([c for c in a.columns if c.startswith(("f_seg_", "f_retail_"))])
    a = a.join(pl.read_parquet(V10 / p.name), on=KEYS, how="left")
    cols = [c for c in a.columns if c.startswith("f_")]
    ok = pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in cols])
    parts.append(a.filter(ok & pl.col("fwd_logret").is_finite()))
d = pl.concat(parts, how="vertical_relaxed"); del parts
d = d.with_columns((pl.col("fwd_logret") * 1e4).alias("y"), pl.col("date").dt.month().alias("month"))
cols = [c for c in d.columns if c.startswith("f_")]
print(f"{len(d)} rows, {d['instrument_id'].n_unique()} stocks, {d['date'].n_unique()} days", flush=True)

V10_ALL = [c for c in cols if c.startswith("f_v10_")]
V10_T = [c for c in V10_ALL if c.startswith("f_v10_tr_")]
V10_Q = [c for c in V10_ALL if c not in V10_T]
TL = [c for c in cols if c.startswith("f_tl_")]
A = [c for c in cols if c not in V10_ALL + TL]
D = A + TL
SETS = {
    "A": ("h1m features as configured", A),
    "AQ": ("A + V10 quote summaries (5/15/30 min OFI, spread, imbalance, 15 min return/vol)", A + V10_Q),
    "AT": ("A + V10 trade flow (1/5/15 min Lee-Ready imbalances, intensities, VWAP gap)", A + V10_T),
    "AV": ("A + all V10 inputs", A + V10_ALL),
    "D": ("A + trade-level signed columns", D),
    "DV": ("D + all V10 inputs", D + V10_ALL),
}
PAIRS = [("AQ", "A"), ("AT", "A"), ("AV", "A"), ("D", "A"), ("DV", "D"), ("DV", "A")]

idx = {c: i for i, c in enumerate(cols)}
train, test = d.filter(pl.col("month") <= 8), d.filter(pl.col("month") >= 9); del d
Xtr = train.select(cols).to_numpy().astype(np.float32)
ytr = np.clip(train["y"].to_numpy(), -100, 100)
Xte = test.select(cols).to_numpy().astype(np.float32)
mu = np.array([Xtr[:, j].astype(np.float64).mean() for j in range(len(cols))])
sd = np.array([Xtr[:, j].astype(np.float64).std() for j in range(len(cols))]); sd[sd == 0] = 1
spread = train.group_by("instrument_id").agg(pl.col("f_spread_bps").mean()).to_pandas()
spread["liquidity"] = pd.qcut(spread.f_spread_bps, 3, labels=["tight", "middle", "wide"]).astype(str)
test_pd = test.select("instrument_id", "date", "month", "y").to_pandas().merge(
    spread[["instrument_id", "liquidity"]], on="instrument_id", how="left")
del train, test


def z(M, j):
    return np.column_stack([np.clip((M[:, j].astype(np.float64) - mu[j]) / sd[j], -5, 5), np.ones(len(M))])


def fit_predict(feats):
    j = [idx[c] for c in feats]
    G, b = np.zeros((len(j) + 1,) * 2), np.zeros(len(j) + 1)
    for s in range(0, len(Xtr), CHUNK):
        Z = z(Xtr[s:s + CHUNK], j); G += Z.T @ Z; b += Z.T @ ytr[s:s + CHUNK]
    w = np.linalg.lstsq(G, b, rcond=None)[0]
    return np.concatenate([z(Xte[s:s + CHUNK], j) @ w for s in range(0, len(Xte), CHUNK)])


def daily_ic(pred, rows=None):
    t = test_pd.assign(p=pred)
    if rows is not None:
        t = t[rows.to_numpy()]
    return t.groupby("date").apply(lambda s: s.p.rank().corr(s.y.rank()), include_groups=False)


def paired(a, b):
    diff = (a - b).dropna()
    return {"days": len(diff), "mean_daily_ic_gain": diff.mean(),
            "t": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))), "days_better": (diff > 0).mean()}


preds, ics, rows = {}, {}, []
months = test_pd.groupby("date").month.first()
for key, (label, feats) in SETS.items():
    preds[key] = fit_predict(feats)
    ic = ics[key] = daily_ic(preds[key])
    row = {"set": key, "features": label, "n_features": len(feats), "ic_sep_dec": ic.mean(),
           "t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))}
    for mo in (9, 10, 11, 12):
        row[f"ic_{mo:02d}"] = ic[months == mo].mean()
    rows.append(row); print(key, round(row["ic_sep_dec"], 4), flush=True)
res = pd.DataFrame(rows).round(4); res.to_csv(OUT / "linear_ic.csv", index=False)
pair = pd.DataFrame([{"set": a, "vs": b, **paired(ics[a], ics[b])} for a, b in PAIRS]).round(4)
pair.to_csv(OUT / "paired.csv", index=False)

brk = []
for a, b in [("AV", "A"), ("DV", "D")]:
    for v in ["tight", "middle", "wide"]:
        r = test_pd.liquidity == v
        ia, ib = daily_ic(preds[a], r), daily_ic(preds[b], r)
        brk.append({"set": a, "vs": b, "liquidity": v, "rows": int(r.sum()), f"ic_vs": ib.mean(),
                    "ic": ia.mean(), **paired(ia, ib)})
brk_df = pd.DataFrame(brk).round(4); brk_df.to_csv(OUT / "breakdown.csv", index=False)

uni = []
for c in V10_ALL:
    if Xte[:, idx[c]].std() == 0:
        uni.append({"feature": c, "ic_sep_dec": np.nan, "t": np.nan}); continue
    ic = daily_ic(Xte[:, idx[c]].astype(np.float64))
    uni.append({"feature": c, "ic_sep_dec": ic.mean(), "t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))})
u = pd.DataFrame(uni).round(4); u.to_csv(OUT / "single_feature_ic.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
for frame in (res, pair, brk_df, u):
    print(frame.to_string(index=False), flush=True)
