# Execution Lab at all three horizons

Rushil Patra's Execution Lab (`visualizer/` on the `rushil` branch) replays saved forecasts against real
quotes and simulates the trades: every horizon, per name, it trades only if the forecast is bigger than the
round-trip cost (spread + fees + edge buffer), fills at the **next** 5 s quote at the ask or bid (at most
25% of the displayed size), holds for one horizon and closes the same way. Gross P&L values the same trades
at the midpoint with no fees; net P&L uses the real fills and fees.

His engine only accepts a 60 s horizon. `lab.py` adds a small subclass of his `Config` that also accepts
30 s and 300 s (one decision per name per horizon, so trades never overlap); everything else is his code,
unchanged. This folder runs it for the 30 s, 1 min and 5 min models on the common sample (169 days,
40 names).

| File | What it is |
|---|---|
| `lab.py` | horizon-aware config, forecast tapes for the three horizons, quote loading from the 5 s NBBO bars |
| `replay_all.py` | replays every common day for every model (main ones, the other trained models and the last-return baseline), at the Lab's default costs and with no fees and no buffer |
| `app.py`, `index.html` | Rushil's dashboard in the deck colors, with a horizon, model and test day picker, precomputed day and whole-period results, and a public mode that never sends prices |
| `Dockerfile`, `deploy.sh` | build and deploy to Cloud Run (`PUBLIC=1` for the public view) |
| `../results/execution_lab/` | `summary.csv` and per model `days.csv` (one row per day); trade-level fills stay in the bucket |

## Online

* **Open:** https://hft-lab.web.app (Firebase Hosting in front of the `hft` Cloud Run service). Anyone with the
  link can open it; it shows the bid, ask and every fill. Deployed with `PUBLIC=1 SHOW_PRICES=1`; without
  `SHOW_PRICES=1` the same service hides every price (`XLAB_PUBLIC=1`).
* **Team:** https://execution-lab-ihlh27elxq-uc.a.run.app, behind Google sign-in (IAP) for the accounts given
  to `deploy.sh`.

Both run on Cloud Run in `hftf-capstone-1109` and scale to zero when unused. The page opens on the selected
model's busiest test day with the precomputed day and whole-period results; Start replay plays a day trade by
trade.

## Results (Lab default costs, 169 days, 40 names, 100 shares a trade)

| Horizon | Model | Trades | Gross | Spread + fees | Net |
|---|---|---|---|---|---|
| 30 s | ridge_D | 1 | +$0.88 | $1.02 | -$0.15 |
| 30 s | LightGBM | 0 | $0 | $0 | $0 |
| 1 min | logit ridge | 14 | +$21.75 | $110.55 | -$88.80 |
| 1 min | GRU | 4,970 | -$453.87 | $9,046.86 | -$9,500.72 |
| 5 min | GRU | 680 | +$1,578.67 | $3,007.70 | -$1,429.02 |
| 5 min | LightGBM | 3,569 | +$2,249.29 | $11,317.14 | -$9,067.85 |

With no fees and no buffer more forecasts pass and every model loses more (-$66.50 to -$86,387.84).

The other trained models do no better at the Lab defaults: 30 s elastic net and OBI ridge never trade, 30 s TCN
nets -$4,504.06 (+$704.65 gross), 5 min logit ridge -$3,308.43 and 5 min MLP -$2,372.75. The last-return
baseline trades all the time and loses $423,090 (5 min) to $1,324,053 (1 min). All 14 models, at both cost
settings, are in `../results/execution_lab/summary.csv`.

## Run it

Get Rushil's code (no data in it): `git archive origin/rushil visualizer | tar -x -C LAB_PARENT`, then
`pip install fastapi uvicorn` next to polars and pandas.

```bash
python replay_all.py --lab LAB_PARENT/visualizer --tapes TAPES --build-tapes \
    --h30s oos_predictions.parquet --h1m lr.parquet,gru.parquet \
    --h5m h5m_run_base,h5m_run_gru,h5m_run_lgbm,h5m_run_mlp
python replay_all.py --lab LAB_PARENT/visualizer --tapes TAPES --bars5s BARS5S OUT --workers 8
python -c 'import lab; lab.split_quotes("BARS5S", lab.common_days("TAPES"), "QUOTES")'  # one file per day
```

To run the dashboard locally (add `XLAB_PUBLIC=1` for the public view):

```bash
HFT_LAB=LAB_PARENT/visualizer XLAB_TAPES=TAPES XLAB_BARS5S=QUOTES XLAB_SUMMARY=OUT/summary.csv XLAB_RESULTS=OUT \
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, pick a horizon, model and day, and press Start replay.
