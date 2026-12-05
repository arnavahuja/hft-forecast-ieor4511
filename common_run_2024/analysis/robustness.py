"""Three robustness checks on the common sample (same 169 days, 10:00 to 15:53 ET).

    python robustness.py --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet --bars5s DIR \
        --h5m run_dir[,run_dir...] OUT_DIR [--fees-bps 1.288] [--reps 2000] [--all-days]

Rows, forecasts and costs are the ones per_name_breakeven.py uses (forecasts are log return forecasts
at every horizon, cost is the full quoted spread plus fees, all in bps). For the main models it writes:
  * monthly.csv: per calendar month, the pooled IC, the daily IC t statistic, and the top 10% gross
    edge, cost and coverage (the top 10% cut is taken within the month)
  * gated.csv: trade only rows where the forecast is larger than k times that row's own round-trip
    cost (k = 1 is "the forecast beats the spread plus fees"); trades, gross, cost, net and coverage
  * bootstrap.csv: 95% intervals for the top 10% gross edge, cost and coverage from resampling whole
    days (the top 10% cut is fixed at the full-sample value; each draw re-weights the days)

--all-days keeps every day each horizon tested (its own window) instead of only the common days.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from per_name_breakeven import h1m, h5m, h30s

MODELS = {"30s": ["ridge_D", "lightgbm"], "1min": ["logit_ridge@1.0.0", "torch_seq@1.0.0"],
          "5min": ["h5m_gru@1.0.0", "lgbm@1.0.0"]}
K = (1.0, 0.5, 0.25)


def common(df, all_days=False):
    days = None
    for (_,), g in df.group_by("horizon"):
        d = set(g["day"].unique().to_list())
        days = d if days is None else (d | days if all_days else d & days)
    return df.filter(pl.col("day").is_in(sorted(days)) & pl.col("sec").is_between(1800, 22980)), len(days)


def top_decile(yh, y, cost):
    sel = np.abs(yh) >= np.quantile(np.abs(yh), 0.9)
    gross = float(np.mean(np.sign(yh[sel]) * y[sel]) * 1e4)
    c = float(np.nanmean(cost[sel]))
    return gross, c, gross / c, int(sel.sum())


def tstat(g):
    daily = np.array([spearmanr(d["yhat"], d["y"]).statistic for _, d in g.group_by("day")
                      if d.height > 2 and d["yhat"].n_unique() > 1], dtype=float)
    daily = daily[np.isfinite(daily)]
    return float(daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily)))) if len(daily) > 2 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h30s")
    ap.add_argument("--h1m")
    ap.add_argument("--bars5s")
    ap.add_argument("--h5m")
    ap.add_argument("out")
    ap.add_argument("--fees-bps", type=float, default=1.288)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--all-days", action="store_true",
                    help="use every day each horizon tested (its own window) instead of the common days")
    a = ap.parse_args()
    keep = [m for v in MODELS.values() for m in v]
    df = pl.concat([h30s(a.h30s), h1m(a.h1m.split(","), a.bars5s), h5m(a.h5m.split(","))])
    df = df.filter(pl.col("yhat").is_finite() & pl.col("y").is_finite())
    df, ndays = common(df, a.all_days)
    print("days:", ndays)
    df = df.filter(pl.col("model").is_in(keep)).with_columns(
        (pl.col("spread") + a.fees_bps).alias("cost"), pl.col("day").str.slice(0, 7).alias("month"))
    rng = np.random.default_rng(7)
    monthly, gated, boot = [], [], []
    for (hz, model), g in df.group_by("horizon", "model", maintain_order=True):
        g = g.filter(pl.col("cost").is_finite())
        for (month,), m in g.group_by("month"):
            yh, y, c = (m[k].to_numpy().astype(float) for k in ("yhat", "y", "cost"))
            gross, cost, cov, n = top_decile(yh, y, c)
            monthly.append(dict(horizon=hz, model=model, month=month, days=m["day"].n_unique(), rows=m.height,
                                ic=float(spearmanr(yh, y).statistic), ic_t=tstat(m),
                                gross_bps=gross, cost_bps=cost, coverage=cov))
        yh, y, c = (g[k].to_numpy().astype(float) for k in ("yhat", "y", "cost"))
        r = np.sign(yh) * y * 1e4
        for k in K:
            sel = np.abs(yh) * 1e4 > k * c
            n = int(sel.sum())
            gross = float(r[sel].mean()) if n else np.nan
            cost = float(c[sel].mean()) if n else np.nan
            gated.append(dict(horizon=hz, model=model, k=k, rows=g.height, trades=n, share=n / g.height,
                              days_with_trades=g.filter(pl.Series(sel))["day"].n_unique() if n else 0,
                              gross_bps=gross, cost_bps=cost, net_bps=gross - cost if n else np.nan,
                              coverage=gross / cost if n else np.nan,
                              gross_t=float(r[sel].mean() / (r[sel].std(ddof=1) / np.sqrt(n))) if n > 2 else np.nan))
        sel = np.abs(yh) >= np.quantile(np.abs(yh), 0.9)
        per_day = (g.with_columns(pl.Series("sel", sel), pl.Series("r", r))
                   .filter(pl.col("sel")).group_by("day")
                   .agg(pl.col("r").sum().alias("r"), pl.col("cost").sum().alias("c"), pl.len().alias("n")))
        all_days = g["day"].unique().sort()
        per_day = pl.DataFrame({"day": all_days}).join(per_day, on="day", how="left").fill_null(0)
        R, C, N = (per_day[k].to_numpy().astype(float) for k in ("r", "c", "n"))
        idx = rng.integers(0, len(R), size=(a.reps, len(R)))
        gross_b, cost_b = R[idx].sum(1) / N[idx].sum(1), C[idx].sum(1) / N[idx].sum(1)
        cov_b = gross_b / cost_b
        q = lambda x: np.percentile(x, [2.5, 97.5])
        boot.append(dict(horizon=hz, model=model, days=len(R), trades=int(N.sum()),
                         gross_bps=R.sum() / N.sum(), gross_lo=q(gross_b)[0], gross_hi=q(gross_b)[1],
                         cost_bps=C.sum() / N.sum(), cost_lo=q(cost_b)[0], cost_hi=q(cost_b)[1],
                         coverage=R.sum() / C.sum(), coverage_lo=q(cov_b)[0], coverage_hi=q(cov_b)[1],
                         p_coverage_ge_1=float((cov_b >= 1).mean())))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mon = pl.DataFrame(monthly).sort("horizon", "model", "month")
    mon.write_csv(out / "monthly.csv")
    pl.DataFrame(gated).write_csv(out / "gated.csv")
    pl.DataFrame(boot).write_csv(out / "bootstrap.csv")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=220, float_precision=4):
        print(mon)
        print(pl.DataFrame(gated))
        print(pl.DataFrame(boot))


if __name__ == "__main__":
    main()
