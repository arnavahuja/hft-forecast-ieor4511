"""Does trade-level signing beat the bar-level trade_flow? Linear check on the h1m features.

Least squares on clipped, standardized features (target: 60 s forward log return on mid_twap,
in bps, clipped at +/-100), fit on January to August 2024 and scored on September to
December. Every feature set is scored on the same rows: valid label and finite values for
every column in any set. IC is Spearman over all stocks and times of a day, then averaged
over days; the paired test is on the per-day difference against Arnav's full set.
Usage: python evaluate.py FEAT_DIR OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

FEAT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
d = pl.concat([pl.read_parquet(p) for p in sorted(FEAT.glob("*.parquet"))], how="vertical_relaxed")
cols = [c for c in d.columns if c.startswith("f_")]
finite = pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in cols])
d = d.filter(finite & pl.col("fwd_logret").is_finite()).with_columns(
    (pl.col("fwd_logret") * 1e4).alias("y"), pl.col("date").dt.month().alias("month"))
print(f"{len(d)} rows, {d['instrument_id'].n_unique()} stocks, {d['date'].n_unique()} days", flush=True)

TF = ["f_trade_sign", "f_trade_sign_tick", "f_trade_sign_emo",
      "f_trade_imbalance_12", "f_trade_imbalance_since_open"]
TL_ALL = [c for c in cols if c.startswith("f_tl_")]
TL_MIRROR = ["f_tl_sign_quote", "f_tl_sign_tick", "f_tl_sign_emo",
             "f_tl_imb_quote_12", "f_tl_imb_quote_open"]  # his five columns, same rules, per print
TL_LR = ["f_tl_sign_lr", "f_tl_imb_lr_12", "f_tl_imb_lr_open"]
ARNAV = [c for c in cols if not c.startswith("f_tl_")]
NO_TF = [c for c in ARNAV if c not in TF]
SETS = {
    "A  Arnav's features (bar-level trade_flow)": ARNAV,
    "B  without trade_flow": NO_TF,
    "C  trade-level in place of trade_flow (same 5 columns)": NO_TF + TL_MIRROR,
    "C2 trade-level Lee-Ready in place of trade_flow (3 columns)": NO_TF + TL_LR,
    "C3 all trade-level columns in place of trade_flow": NO_TF + TL_ALL,
    "D  Arnav's features + all trade-level columns": ARNAV + TL_ALL,
}
train = d.filter(pl.col("month") <= 8)
test = d.filter(pl.col("month") >= 9)
X = lambda df, f: df.select(f).to_numpy().astype(np.float64)
ytr = np.clip(train["y"].to_numpy(), -100, 100)
test_pd = test.select("date", "month", "y").to_pandas()


def daily_ic(pred: np.ndarray) -> pd.Series:
    t = test_pd.assign(p=pred)
    return t.groupby("date").apply(lambda s: s.p.rank().corr(s.y.rank()), include_groups=False)


preds, rows = {}, []
for name, feats in SETS.items():
    A = X(train, feats); mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1
    Z = lambda M: np.column_stack([np.clip((M - mu) / sd, -5, 5), np.ones(len(M))])
    w = np.linalg.lstsq(Z(A), ytr, rcond=None)[0]
    preds[name] = Z(X(test, feats)) @ w
    ic = daily_ic(preds[name]); m = pd.Series(test_pd.groupby("date").month.first())
    row = {"features": name, "n_features": len(feats), "ic_sep_dec": ic.mean(),
           "t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))}
    for mo in (9, 10, 11, 12):
        row[f"ic_{mo:02d}"] = ic[m == mo].mean()
    rows.append(row); print(name, round(row["ic_sep_dec"], 4), flush=True)
res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "linear_ic.csv", index=False)

base = daily_ic(preds[list(SETS)[0]])
paired = []
for name in list(SETS)[1:]:
    diff = daily_ic(preds[name]) - base
    paired.append({"vs A": name, "days": len(diff), "mean_daily_ic_gain": diff.mean(),
                   "t": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))),
                   "days_better": (diff > 0).mean()})
pair = pd.DataFrame(paired).round(4)
pair.to_csv(OUT / "paired_vs_arnav.csv", index=False)

uni = []
for c in TF + TL_ALL:
    ic = test_pd.assign(p=test[c].to_numpy()).groupby("date").apply(
        lambda s: s.p.rank().corr(s.y.rank()), include_groups=False)
    uni.append({"feature": c, "kind": "bar-level (Arnav)" if c in TF else "trade-level",
                "ic_sep_dec": ic.mean(), "t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))})
u = pd.DataFrame(uni).round(4)
u.to_csv(OUT / "single_feature_ic.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
print(res.to_string(index=False)); print(pair.to_string(index=False)); print(u.to_string(index=False))
