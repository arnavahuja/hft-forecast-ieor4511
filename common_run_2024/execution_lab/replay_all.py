"""Replay the saved forecasts of all three horizons through the Execution Lab, day by day.

    python replay_all.py --lab VISUALIZER_DIR --tapes TAPES_DIR --bars5s DIR OUT_DIR [--workers 8] [--days N]
    python replay_all.py --lab VISUALIZER_DIR --tapes TAPES_DIR --build-tapes \
        --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet --h5m run_dir[,run_dir...]

Same rules at every horizon: every horizon_s seconds, per name, trade only if |forecast| beats the round-trip
cost (spread + 2 x fee per share + edge buffer); fill at the NEXT 5 s quote at the ask or bid, at most 25% of
the displayed size; hold one horizon and close the same way. Two cost settings: the Execution Lab defaults
($0.003 a share, 0.5 bps buffer) and no fees with no buffer. The days are the common sample.

Writes summary.csv, and per horizon, model and setting a folder with days.csv and trades.csv.
--skip-existing replays only the models not already in OUT_DIR (to add models to an earlier run).
--sweep replays the main models at 0 ms, 10 ms, 5 s and 10 s latency under both cost settings, and also
writes every decision at the Lab defaults (forecast, cost hurdle, action) to decisions.parquet for diagnostics.py.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import lab


def run_day(job):
    lab_dir, tapes, bars, horizon, model, setting, overrides, keep_decisions, day, tmp = job
    lab.use_lab(lab_dir)
    from hft.engine import Engine
    tape = lab.forecast_tape(lab.tape_rows(tapes, horizon, model, day),
                             Path(tmp) / f"{horizon}_{model}_{setting}_{day}_{os.getpid()}.csv",
                             f"{horizon} {lab.MODELS[horizon][model]}")
    eng = Engine(tape, lab.horizon_config(lab.HORIZONS[horizon], **overrides))
    for _ in eng.replay(lab.quotes(bars, day)):
        pass
    s = eng.summary()
    pred = pd.DataFrame(eng.predictions)
    row = dict(day=day, decisions=len(pred), entries=int((pred.action != "HOLD").sum()) if len(pred) else 0,
               fills=len(eng.fills), net_pnl=s["net_pnl"], gross_pnl=s["gross_pnl"], fees=s["fees"],
               execution_cost=s["execution_cost"], turnover=s["turnover"], open_inventory=s["open_inventory"],
               median_abs_forecast_bps=float(pred.prediction_bps.abs().median()) if len(pred) else np.nan,
               p99_abs_forecast_bps=float(pred.prediction_bps.abs().quantile(0.99)) if len(pred) else np.nan,
               median_hurdle_bps=float((pred.roundtrip_cost_bps + eng.c.threshold_bps).median()) if len(pred) else np.nan)
    fills = pd.DataFrame(eng.fills)
    if len(fills):
        fills.insert(0, "day", day)
    if keep_decisions and len(pred):
        pred = pred[["timestamp", "symbol", "prediction_bps", "roundtrip_cost_bps", "action"]].copy()
        pred["hurdle_bps"] = pred.roundtrip_cost_bps + eng.c.threshold_bps
        row["decisions_frame"] = pred
    return row, fills


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True)
    ap.add_argument("--tapes", required=True)
    ap.add_argument("--bars5s")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--build-tapes", action="store_true")
    ap.add_argument("--h30s")
    ap.add_argument("--h1m")
    ap.add_argument("--h5m")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--days", type=int, default=0, help="only the first N days (quick test)")
    ap.add_argument("--sweep", action="store_true",
                    help="main models only, every cost setting at 0 ms, 10 ms, 5 s and 10 s latency, with decisions")
    ap.add_argument("--skip-existing", action="store_true",
                    help="keep models whose days.csv is already in OUT_DIR and only replay the others")
    a = ap.parse_args()
    if a.build_tapes:
        lab.build_tapes(a.h30s, a.h1m.split(","), a.h5m.split(","), a.tapes)
        return
    out = Path(a.out)
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    days = lab.common_days(a.tapes)
    days = days[:a.days] if a.days else days
    print("days:", len(days), days[0], "to", days[-1], flush=True)
    summary = []
    done = {}
    if a.skip_existing and (out / "summary.csv").exists():
        done = {(r["horizon"], r["model"], r["setting"]): r for r in pd.read_csv(out / "summary.csv").to_dict("records")}
    settings = lab.SWEEP if a.sweep else lab.SETTINGS
    with ProcessPoolExecutor(a.workers) as ex:
        for horizon, models in lab.MODELS.items():
            for model, label in models.items():
                if a.sweep and model not in lab.MAIN[horizon]:
                    continue
                for setting, overrides in settings.items():
                    if (horizon, label, setting) in done and (out / lab.folder(horizon, model, setting) / "days.csv").exists():
                        summary.append(done[(horizon, label, setting)])
                        continue
                    jobs = [(a.lab, a.tapes, a.bars5s, horizon, model, setting, overrides, a.sweep and setting == "default_lat10", d,
                             str(out / "tmp")) for d in days]
                    res = list(ex.map(run_day, jobs))
                    decisions = [r.pop("decisions_frame") for r, _ in res if "decisions_frame" in r]
                    rows = pd.DataFrame([r for r, _ in res])
                    fills = [x for _, x in res if len(x)]
                    sub = out / lab.folder(horizon, model, setting)
                    sub.mkdir(parents=True, exist_ok=True)
                    rows.to_csv(sub / "days.csv", index=False)
                    (pd.concat(fills) if fills else pd.DataFrame()).to_csv(sub / "trades.csv", index=False)
                    if decisions:
                        pd.concat(decisions).to_parquet(sub / "decisions.parquet", index=False)
                    daily = rows.net_pnl.to_numpy()
                    summary.append(dict(
                        horizon=horizon, model=label, setting=setting,
                        latency_ms=overrides.get("latency_ms", 10), days=len(rows),
                        decisions=int(rows.decisions.sum()), entries=int(rows.entries.sum()),
                        fills=int(rows.fills.sum()), days_with_trades=int((rows.fills > 0).sum()),
                        gross_pnl=rows.gross_pnl.sum(), fees=rows.fees.sum(),
                        execution_cost=rows.execution_cost.sum(), net_pnl=rows.net_pnl.sum(),
                        worst_day=daily.min(), best_day=daily.max(),
                        daily_sharpe_annualized=float(np.sqrt(252) * daily.mean() / daily.std(ddof=1))
                        if daily.std(ddof=1) > 0 else np.nan,
                        median_abs_forecast_bps=rows.median_abs_forecast_bps.median(),
                        p99_abs_forecast_bps=rows.p99_abs_forecast_bps.median(),
                        median_hurdle_bps=rows.median_hurdle_bps.median(),
                        open_inventory_days=int(rows.open_inventory.sum())))
                    print(pd.DataFrame(summary[-1:]).to_string(index=False, header=len(summary) == 1), flush=True)
                    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    (out / "tmp").rmdir()
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.DataFrame(summary))


if __name__ == "__main__":
    main()
