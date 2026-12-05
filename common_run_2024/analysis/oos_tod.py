"""Two follow-up checks on the common sample (same 169 days, same rows and costs as robustness.py).

    python oos_tod.py --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet --bars5s DIR \
        --h5m run_dir[,run_dir...] OUT_DIR [--fees-bps 1.288] [--all-days]

  * oos_cut.csv: the headline top 10% cut uses a threshold on |forecast| taken over the whole test
    period. Here each month's threshold is the 90th percentile of |forecast| in the month before, so
    the cut uses only past forecasts. Months June to December (May has no earlier common month); the
    full-period cut on the same months is next to it for comparison.
  * time_of_day.csv: per half hour from 9:30 to 16:00 ET (all hours, not only 10:00 to 15:53), the
    IC, the mean round-trip cost, the share of the full-period top 10% that falls in that half hour,
    and the top 10% gross edge and coverage with the cut taken within that half hour.

--all-days keeps every day each horizon tested (its own window) instead of only the common days.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from per_name_breakeven import h1m, h5m, h30s
from robustness import MODELS, top_decile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h30s")
    ap.add_argument("--h1m")
    ap.add_argument("--bars5s")
    ap.add_argument("--h5m")
    ap.add_argument("out")
    ap.add_argument("--fees-bps", type=float, default=1.288)
    ap.add_argument("--all-days", action="store_true",
                    help="use every day each horizon tested (its own window) instead of the common days")
    a = ap.parse_args()
    keep = [m for v in MODELS.values() for m in v]
    df = pl.concat([h30s(a.h30s), h1m(a.h1m.split(","), a.bars5s), h5m(a.h5m.split(","))])
    df = df.filter(pl.col("yhat").is_finite() & pl.col("y").is_finite())
    days = None
    for (_,), g in df.group_by("horizon"):
        d = set(g["day"].unique().to_list())
        days = d if days is None else (d | days if a.all_days else d & days)
    df = df.filter(pl.col("day").is_in(sorted(days)) & pl.col("model").is_in(keep)).with_columns(
        (pl.col("spread") + a.fees_bps).alias("cost"), pl.col("day").str.slice(0, 7).alias("month"),
        (pl.col("sec") // 1800).alias("slot"))
    df = df.filter(pl.col("cost").is_finite())
    print("common days:", len(days))
    oos, tod = [], []
    for (hz, model), g in df.group_by("horizon", "model", maintain_order=True):
        # out-of-sample cut, on the headline window 10:00 to 15:53
        w = g.filter(pl.col("sec").is_between(1800, 22980))
        months = sorted(w["month"].unique().to_list())
        q = {m: float(np.quantile(np.abs(w.filter(pl.col("month") == m)["yhat"].to_numpy()), 0.9)) for m in months}
        full_thr = float(np.quantile(np.abs(w["yhat"].to_numpy()), 0.9))
        ev = w.filter(pl.col("month").is_in(months[1:]))
        thr = ev["month"].replace_strict({m: q[p] for p, m in zip(months, months[1:])}, return_dtype=pl.Float64)
        yh, y, c = (ev[k].to_numpy().astype(float) for k in ("yhat", "y", "cost"))
        r = np.sign(yh) * y * 1e4
        row = dict(horizon=hz, model=model, months=f"{months[1]} to {months[-1]}", rows=ev.height)
        for tag, sel in (("past", np.abs(yh) >= thr.to_numpy()), ("full", np.abs(yh) >= full_thr)):
            n = int(sel.sum())
            row |= {f"{tag}_share": n / ev.height, f"{tag}_gross_bps": float(r[sel].mean()),
                    f"{tag}_cost_bps": float(c[sel].mean()), f"{tag}_coverage": float(r[sel].mean() / c[sel].mean())}
        oos.append(row)
        # time of day, all hours
        yh, y, c = (g[k].to_numpy().astype(float) for k in ("yhat", "y", "cost"))
        in_top = np.abs(yh) >= np.quantile(np.abs(yh), 0.9)
        slots = g["slot"].to_numpy()
        for s in sorted(set(slots.tolist())):
            m = slots == s
            if m.sum() < 100:
                continue
            gross, cost, cov, n = top_decile(yh[m], y[m], c[m])
            h0 = 9 * 60 + 30 + 30 * int(s)
            tod.append(dict(horizon=hz, model=model, slot=f"{h0 // 60:02d}:{h0 % 60:02d}", rows=int(m.sum()),
                            ic=float(spearmanr(yh[m], y[m]).statistic), cost_bps=float(c[m].mean()),
                            share_of_top10=float(in_top[m].sum() / in_top.sum()),
                            top10_gross_bps=gross, top10_cost_bps=cost, top10_coverage=cov))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(oos).write_csv(out / "oos_cut.csv")
    pl.DataFrame(tod).write_csv(out / "time_of_day.csv")
    with pl.Config(tbl_rows=120, tbl_cols=20, tbl_width_chars=240, float_precision=4):
        print(pl.DataFrame(oos))
        print(pl.DataFrame(tod))


if __name__ == "__main__":
    main()
