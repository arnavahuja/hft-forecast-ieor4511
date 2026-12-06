"""Score the 30s group's out-of-sample predictions with the shared cross-horizon metrics.

    python score_h30s_shared.py oos_predictions.parquet OUT_DIR [--fees-bps 1.288] [--spacing 30]

Same definitions as the 1 min and 5 min shared scorers (oos_work/common_5min/.../h5m/shared/metrics.py):
  * rows on a fixed clock from the session open (one row per name every `spacing` seconds)
  * IC: pooled Spearman of forecast vs realised log return; t from the spread of daily ICs
  * balanced accuracy lift: three-class balanced accuracy minus 1/3, classes from a 1 bp dead zone
  * coverage ratio: mean signed log return (bps) of the top decile of |forecast| over the
    round-trip cost (mean full quoted spread of those rows plus fees)
The 30s models are regressions, so the predicted class is the forecast's sign outside the same
1 bp dead zone (the 30s protocol's ternary scheme); last_sign uses the plain sign, as in us_metrics.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEAD_BPS = 1.0


def classes(logret_bps, dead):
    return np.where(logret_bps > dead, 1, np.where(logret_bps < -dead, -1, 0))


def rank_ic(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("out")
    ap.add_argument("--fees-bps", type=float, default=1.288)
    ap.add_argument("--spacing", type=int, default=30)
    a = ap.parse_args()
    cols = ["ticker", "date", "t_ns", "session_start_ns", "future_return", "spread_bps", "score", "model"]
    df = pd.read_parquet(a.predictions, columns=cols)
    df = df[np.isfinite(df.future_return) & np.isfinite(df.score)]
    df = df[(df.t_ns - df.session_start_ns) % (a.spacing * 10**9) == 0]
    # identical keys for every model, as the shared scorer requires
    n_models = df.model.nunique()
    keys = df.groupby(["ticker", "date", "t_ns"]).model.transform("nunique")
    dropped = int((keys != n_models).sum())
    df = df[keys == n_models].copy()
    df["y"] = np.log1p(df.future_return)
    # the forecast is a simple return; log1p only matters past 1 bp in the 4th decimal, and it is
    # undefined for the few TCN blow-ups at or below -100%, so keep the raw score as the forecast
    df["yhat"] = df.score
    truth_all = classes(df.y.to_numpy() * 1e4, DEAD_BPS)
    df["truth"] = truth_all
    rows, daily_parts = [], []
    for model, g in df.groupby("model", sort=True):
        yhat, y = g.yhat.to_numpy(), g.y.to_numpy()
        pred = np.sign(yhat).astype(int) if model == "last_sign" else classes(yhat * 1e4, DEAD_BPS)
        truth = g.truth.to_numpy()
        ba = np.mean([(pred[truth == c] == c).mean() for c in (-1, 0, 1)]) if all((truth == c).any() for c in (-1, 0, 1)) else np.nan
        daily = g.groupby("date").apply(lambda d: rank_ic(d.yhat.to_numpy(), d.y.to_numpy()), include_groups=False)
        daily_parts.append(pd.DataFrame({"model": model, "date": daily.index, "ic": daily.values}))
        good = daily.dropna().to_numpy()
        t = good.mean() / (good.std(ddof=1) / np.sqrt(len(good))) if len(good) > 1 and good.std(ddof=1) > 0 else np.nan
        cut = np.quantile(np.abs(yhat), 0.9)
        sel = np.abs(yhat) >= cut
        gross = float(np.mean(np.sign(yhat[sel]) * y[sel]) * 1e4)
        spread = float(g.spread_bps.to_numpy()[sel].mean())
        row = dict(horizon="h30s", market="US L1", model=model, n_names=g.ticker.nunique(),
                   n_sessions=g.date.nunique(), n_rows_nonoverlap=len(g), bal_acc_lift=ba - 1 / 3,
                   ic=rank_ic(yhat, y), ic_daily_mean=float(good.mean()) if len(good) else np.nan,
                   ic_t=t, n_ic_days=len(good), gross_bps_top_decile=gross, full_spread_bps=spread)
        for tag, fees in (("nofees", 0.0), ("fees30s", a.fees_bps)):
            row[f"roundtrip_cost_bps_{tag}"] = spread + fees
            row[f"coverage_ratio_{tag}"] = gross / (spread + fees)
        row["n_top_decile"] = int(sel.sum())
        rows.append(row)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "shared_metrics_h30s.csv", index=False)
    pd.concat(daily_parts).to_csv(out / "daily_ic_h30s.csv", index=False)
    json.dump(dict(spacing_seconds=a.spacing, dead_zone_bps=DEAD_BPS, fees_bps=a.fees_bps,
                   rows_dropped_for_key_mismatch=dropped, source=a.predictions),
              open(out / "scoring_meta.json", "w"), indent=2)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(res[["model", "n_sessions", "n_rows_nonoverlap", "ic", "ic_t", "bal_acc_lift",
                   "gross_bps_top_decile", "roundtrip_cost_bps_fees30s", "coverage_ratio_fees30s"]].round(4))
    print("rows dropped for key mismatch:", dropped)


if __name__ == "__main__":
    main()
