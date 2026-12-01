"""Does trade-level signing beat the bar-level trade_flow? Linear check on the h1m features.

Least squares on clipped, standardized features (target: 60 s forward log return on mid_twap,
in bps, clipped at +/-100), fit on January to August 2024 and scored on September to
December. Every feature set is scored on the same rows: valid label and finite values for
every column in any set. IC is Spearman over all stocks and times of a day, then averaged
over days; the paired tests are on the per-day difference between two sets.

Sets with the flow split (``f_seg_*``, ``f_retail_*``) are scored when ``build.py`` found the
split bars. Sets marked X add the pipeline's cross-stock columns (``f_mkt_*`` / ``f_rel_*``,
the equal-weighted mean over the 50 names at that time and each name's deviation from it) for
every source in ``datasets.CROSS_SOURCES`` the set has.

Writes ``linear_ic.csv``, ``paired.csv``, ``single_feature_ic.csv``, ``breakdown.csv`` (the
paired gains by spread tercile and time of day) and ``predictions.parquet`` (the test
predictions of every set, which ``execution.py`` trades on) to OUT_DIR.

Usage: python evaluate.py FEAT_DIR OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from hft_forecast.ml.datasets import CROSS_SOURCES

FEAT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
d = pl.concat([pl.read_parquet(p) for p in sorted(FEAT.glob("*.parquet"))], how="vertical_relaxed")
sources = [c for c in CROSS_SOURCES if c in d.columns]
d = d.with_columns(pl.col(c).mean().over("timestamp").alias(f"f_mkt_{c[2:]}") for c in sources)
d = d.with_columns((pl.col(c) - pl.col(f"f_mkt_{c[2:]}")).alias(f"f_rel_{c[2:]}") for c in sources)
cols = [c for c in d.columns if c.startswith("f_")]
finite = pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in cols])
et = pl.col("timestamp").dt.convert_time_zone("America/New_York")
d = d.filter(finite & pl.col("fwd_logret").is_finite()).with_columns(
    (pl.col("fwd_logret") * 1e4).alias("y"), pl.col("date").dt.month().alias("month"),
    (et.dt.hour().cast(pl.Int32) * 60 + et.dt.minute().cast(pl.Int32)).alias("minute"))
print(f"{len(d)} rows, {d['instrument_id'].n_unique()} stocks, {d['date'].n_unique()} days", flush=True)

TF = ["f_trade_sign", "f_trade_sign_tick", "f_trade_sign_emo",
      "f_trade_imbalance_12", "f_trade_imbalance_since_open"]
TL_ALL = [c for c in cols if c.startswith("f_tl_")]
TL_MIRROR = ["f_tl_sign_quote", "f_tl_sign_tick", "f_tl_sign_emo",
             "f_tl_imb_quote_12", "f_tl_imb_quote_open"]  # his five columns, same rules, per print
TL_LR = ["f_tl_sign_lr", "f_tl_imb_lr_12", "f_tl_imb_lr_open"]
SPLIT = [c for c in cols if c.startswith(("f_seg_", "f_retail_"))]
CROSS = [c for c in cols if c.startswith(("f_mkt_", "f_rel_"))]
ARNAV = [c for c in cols if not c.startswith(("f_tl_", "f_seg_", "f_retail_", "f_mkt_", "f_rel_"))]
NO_TF = [c for c in ARNAV if c not in TF]


def cross(feats: list[str]) -> list[str]:
    """The set plus the market and relative columns of whichever cross sources it has."""
    return feats + [c for c in CROSS if f"f_{c[6:]}" in feats]


SETS = {
    "A": ("Arnav's features (bar-level trade_flow)", ARNAV),
    "B": ("A without trade_flow", NO_TF),
    "C": ("trade-level in place of trade_flow (same 5 columns)", NO_TF + TL_MIRROR),
    "C2": ("trade-level Lee-Ready in place of trade_flow (3 columns)", NO_TF + TL_LR),
    "C3": ("all trade-level columns in place of trade_flow", NO_TF + TL_ALL),
    "D": ("A + all trade-level columns", ARNAV + TL_ALL),
    "AX": ("A + cross-stock", cross(ARNAV)),
    "DX": ("D + cross-stock (incl. market Lee-Ready imbalance)", cross(ARNAV + TL_ALL)),
}
PAIRS = [("B", "A"), ("C", "A"), ("C2", "A"), ("C3", "A"), ("D", "A"), ("AX", "A"), ("DX", "AX"),
         ("DX", "A")]
if SPLIT:
    SETS["E"] = ("D + flow split (venue, size, retail)", ARNAV + TL_ALL + SPLIT)
    SETS["EX"] = ("E + cross-stock (incl. market retail imbalance)", cross(ARNAV + TL_ALL + SPLIT))
    PAIRS += [("E", "D"), ("EX", "DX"), ("EX", "A")]

train = d.filter(pl.col("month") <= 8)
test = d.filter(pl.col("month") >= 9)
X = lambda df, f: df.select(f).to_numpy().astype(np.float64)
ytr = np.clip(train["y"].to_numpy(), -100, 100)
# liquidity terciles by each name's mean quoted spread over the training months
spread = train.group_by("instrument_id").agg(pl.col("f_spread_bps").mean()).to_pandas()
spread["liquidity"] = pd.qcut(spread.f_spread_bps, 3, labels=["tight", "middle", "wide"]).astype(str)
# the first 30 min have no rows: the 360-bar features are not filled until 10:00
TOD = [(600, 690, "10:00-11:30"), (690, 840, "11:30-14:00"), (840, 930, "14:00-15:30"),
       (930, 960, "15:30-16:00")]
test_pd = test.select("instrument_id", "timestamp", "date", "month", "minute", "y").to_pandas()
test_pd = test_pd.merge(spread[["instrument_id", "liquidity"]], on="instrument_id", how="left")
test_pd["tod"] = ""
for lo, hi, label in TOD:
    test_pd.loc[(test_pd.minute >= lo) & (test_pd.minute < hi), "tod"] = label


def daily_ic(pred: np.ndarray, rows: pd.Series | None = None) -> pd.Series:
    t = test_pd.assign(p=pred)
    if rows is not None:
        t = t[rows.to_numpy()]
    if t.empty:
        return pd.Series(dtype=float)
    return t.groupby("date").apply(lambda s: s.p.rank().corr(s.y.rank()), include_groups=False)


def paired(a: pd.Series, b: pd.Series) -> dict:
    diff = (a - b).dropna()
    if len(diff) < 2:
        return {"days": len(diff), "mean_daily_ic_gain": np.nan, "t": np.nan, "days_better": np.nan}
    return {"days": len(diff), "mean_daily_ic_gain": diff.mean(),
            "t": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))), "days_better": (diff > 0).mean()}


preds, ics, rows = {}, {}, []
months = pd.Series(test_pd.groupby("date").month.first())
for key, (label, feats) in SETS.items():
    A = X(train, feats); mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1
    Z = lambda M: np.column_stack([np.clip((M - mu) / sd, -5, 5), np.ones(len(M))])
    w = np.linalg.lstsq(Z(A), ytr, rcond=None)[0]
    preds[key] = Z(X(test, feats)) @ w
    ic = ics[key] = daily_ic(preds[key])
    row = {"set": key, "features": label, "n_features": len(feats), "ic_sep_dec": ic.mean(),
           "t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))}
    for mo in (9, 10, 11, 12):
        row[f"ic_{mo:02d}"] = ic[months == mo].mean()
    rows.append(row); print(key, label, round(row["ic_sep_dec"], 4), flush=True)
res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "linear_ic.csv", index=False)
pair = pd.DataFrame([{"set": a, "vs": b, **paired(ics[a], ics[b])} for a, b in PAIRS]).round(4)
pair.to_csv(OUT / "paired.csv", index=False)
out = test.select("instrument_id", "timestamp", "date", "y").with_columns(
    pl.Series(f"pred_{k}", v.astype(np.float32)) for k, v in preds.items())
out.write_parquet(OUT / "predictions.parquet")

# Where does the gain come from: the same paired test inside each liquidity tercile and
# each part of the session (IC over the rows of that group each day).
brk = []
for a, b in [p for p in PAIRS if p in [("D", "A"), ("DX", "AX"), ("E", "D"), ("EX", "DX")]]:
    for dim, values in (("liquidity", ["tight", "middle", "wide"]), ("tod", [t[2] for t in TOD])):
        for v in values:
            rows_v = test_pd[dim] == v
            ia, ib = daily_ic(preds[a], rows_v), daily_ic(preds[b], rows_v)
            brk.append({"set": a, "vs": b, "by": dim, "group": v, "rows": int(rows_v.sum()),
                        f"ic_{b}": ib.mean(), "ic": ia.mean(), **paired(ia, ib)})
brk_df = pd.DataFrame(brk).round(4)
brk_df.to_csv(OUT / "breakdown.csv", index=False)

uni = []
for c in TF + TL_ALL + SPLIT + [c for c in CROSS if "tl_" in c or "retail" in c]:
    ic = test_pd.assign(p=test[c].to_numpy()).groupby("date").apply(
        lambda s: s.p.rank().corr(s.y.rank()), include_groups=False)
    kind = ("bar-level (Arnav)" if c in TF else "flow split" if c in SPLIT
            else "cross-stock" if c in CROSS else "trade-level")
    uni.append({"feature": c, "kind": kind, "ic_sep_dec": ic.mean(),
                "t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))})
u = pd.DataFrame(uni).round(4)
u.to_csv(OUT / "single_feature_ic.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
for frame in (res, pair, brk_df, u):
    print(frame.to_string(index=False), flush=True)
