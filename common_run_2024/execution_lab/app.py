"""HFT Forecast Replay (hft-lab.web.app): Rushil's Execution Lab server and dashboard for all three horizons, with
a horizon, model and day picker, precomputed results and diagnostics added. Run from this folder:

    HFT_LAB=VISUALIZER_DIR XLAB_TAPES=TAPES_DIR XLAB_BARS5S=BARS_DIR [XLAB_SUMMARY=summary.csv] \
        [XLAB_RESULTS=RESULTS_DIR] [XLAB_DIAG=../results/execution_lab/diagnostics] \
        python -m uvicorn app:app --host 127.0.0.1 --port 8000

The quotes are licensed WRDS data: XLAB_PUBLIC=1 keeps every price out of the browser (see deploy.sh).
"""
import os
import tempfile
from pathlib import Path

import pandas as pd
from fastapi.responses import FileResponse

import lab

HERE = Path(__file__).resolve().parent
lab.use_lab(os.environ["HFT_LAB"])
import hft.server as srv  # noqa: E402

TAPES, BARS = os.environ["XLAB_TAPES"], os.environ["XLAB_BARS5S"]
DAYS = lab.common_days(TAPES)

srv.Config = lab.horizon_config  # /info shows the default (60 s) settings


def prepare(overrides, replay_variant="supplied"):
    if replay_variant != "supplied":
        raise ValueError("Only the supplied forecasts can be replayed here")
    horizon, model, day = overrides.pop("horizon", "1min"), overrides.pop("model", None), overrides.pop("day", DAYS[0])
    if horizon not in lab.MODELS or model not in lab.MODELS[horizon] or day not in DAYS:
        raise ValueError("Pick a horizon, one of its models and a test day")
    label = f"{horizon} {lab.MODELS[horizon][model]}"
    with tempfile.TemporaryDirectory() as tmp:
        tape = lab.forecast_tape(lab.tape_rows(TAPES, horizon, model, day), Path(tmp) / "tape.csv", label)
    manifest = {"source": f"WRDS TAQ NBBO, 5 s bars, 40 names, {day} (out of sample)",
                "warnings": [f"{label}: saved out-of-sample forecasts, one decision per name every "
                             f"{lab.HORIZONS[horizon]} s, held {lab.HORIZONS[horizon]} s. Market orders only."]}
    return lab.quotes(BARS, day), tape, lab.horizon_config(lab.HORIZONS[horizon], **overrides), manifest


srv._prepare_replay = prepare

# XLAB_PUBLIC=1 is the public view: the replay runs on the same quotes, but no bid, ask, mid or fill price
# is ever sent to the browser (the WRDS license does not allow publishing them). It still shows the
# forecasts, the cost hurdle, the trades and the P&L.
PUBLIC = os.getenv("XLAB_PUBLIC") == "1"
# XLAB_WS_HOST: when the page is served through a proxy without WebSocket support (Firebase Hosting on
# hft-lab.web.app), the browser opens the replay stream on the Cloud Run host directly.


class PublicEngine(srv.Engine):
    def replay(self, df):
        for tick in super().replay(df):
            tick["quotes"] = [{"symbol": q["symbol"]} for q in tick["quotes"]]
            tick["events"] = [{k: v for k, v in e.items() if k not in ("price", "mid")} for e in tick["events"]]
            tick["portfolio"] = {k: v for k, v in tick["portfolio"].items() if k not in HIDE}
            yield tick

    def summary(self):
        return {k: v for k, v in super().summary().items() if k not in HIDE}


HIDE = ("gross_exposure", "equity")  # exposure / shares would give the price back


if PUBLIC:
    srv.Engine = PublicEngine
app = srv.app
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) not in ("/", "/info")]


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/info")
def info():
    return {"source": "WRDS TAQ NBBO, 5 s bars, 40 names, out-of-sample test days",
            "model": "pick a horizon, model and day", "config": lab.horizon_config().__dict__, "warnings": [],
            "public": PUBLIC, "ws_host": os.getenv("XLAB_WS_HOST")}


@app.get("/days")
def days(horizon: str, model: str):
    """Precomputed day-by-day results of replay_all.py for one model, at both cost settings."""
    if horizon not in lab.MODELS or model not in lab.MODELS[horizon] or not os.getenv("XLAB_RESULTS"):
        return {}
    keep = ["day", "entries", "fills", "net_pnl", "gross_pnl", "fees", "execution_cost",
            "median_abs_forecast_bps", "median_hurdle_bps"]
    out = {}
    for setting in lab.SETTINGS:
        f = Path(os.environ["XLAB_RESULTS"]) / lab.folder(horizon, model, setting) / "days.csv"
        if f.exists():
            d = pd.read_csv(f)[keep].round(4)
            out[setting] = d.astype(object).where(d.notna(), None).to_dict("records")
    return out


@app.get("/diagnostics")
def diagnostics(horizon: str, model: str):
    """diagnostics.py output for one of the main models: the latency sweep, and results by hour and by stock."""
    folder = Path(os.getenv("XLAB_DIAG", HERE.parent / "results" / "execution_lab" / "diagnostics"))
    if horizon not in lab.MAIN or model not in lab.MAIN[horizon] or not folder.exists():
        return {}
    out = {}
    for name in ("latency", "by_hour", "by_symbol"):
        if (folder / f"{name}.csv").exists():
            d = pd.read_csv(folder / f"{name}.csv")
            d = d[(d.horizon == horizon) & (d.model == lab.MODELS[horizon][model])].round(4)
            out[name] = d.astype(object).where(d.notna(), None).to_dict("records")
    return out


@app.get("/choices")
def choices():
    summary = []
    if os.getenv("XLAB_SUMMARY") and Path(os.environ["XLAB_SUMMARY"]).exists():
        s = pd.read_csv(os.environ["XLAB_SUMMARY"]).round(2)
        summary = s.astype(object).where(s.notna(), None).to_dict("records")
    return {"horizons": {h: {"seconds": lab.HORIZONS[h], "models": m, "main": lab.MAIN[h]} for h, m in lab.MODELS.items()},
            "days": DAYS, "summary": summary}
