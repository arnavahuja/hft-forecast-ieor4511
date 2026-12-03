# Occudo Execution Lab
**Columbia × Occudo P041 | WRDS TAQ L1 | One-minute return prediction → simulated execution**

A local, standalone research simulator and presentation dashboard. No broker connection, no live orders, no API keys. Synthetic data is generated on demand and visibly labeled. The demonstration baseline is NOT the capstone's trained model, and its returns are NOT empirical evidence.

## Connect your V10 employer-features notebook

**The V10 integration is now included.** Start with [the step-by-step V10 guide](docs/V10_INTEGRATION.md) or open [the Colab companion](notebooks/Connect_V10_to_Execution_Lab.ipynb). Your original training notebook does not need to change or retrain.

The exporter accepts the completed V10 `predictions.csv`, frozen March calibration and full five-second feature cache. It converts New York timestamps to UTC, keeps sizes in shares and excludes future labels. It creates a portable `v10_replay_bundle.zip` with recorded provenance, checksums and an execution configuration. Forecast mode displays the saved model outputs. Optional checkpoint mode runs the actual neural network during replay on precomputed causal features, reconstructing V10's GRU, pressure head and stock embedding, and checks prediction parity before export.

Unzip that bundle under `data/`, then run:

```bash
python -m hft.cli --bundle data/v10_replay_bundle --out runs/v10
unset HFT_DATA HFT_MODEL HFT_SIZE_MULTIPLIER HFT_MIN_DATE
export HFT_BUNDLE="$PWD/data/v10_replay_bundle"
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

For checkpoint mode, first install `python -m pip install -r requirements-v10.txt`. Forecast-only replay needs no PyTorch. Bundle mode uses its exported period instead of the older default July date filter. V10's actual March/April folds are **development periods**; May and June are not loaded by that notebook. Saved forecast CSVs contain target-valid research endpoints; this limits trading conclusions. Checkpoint mode independently evaluates every scheduled endpoint with valid past/current feature history. Feature generation happens at export, so inference timing is not full signal-pipeline latency.

The supplied notebook contained code but no saved execution outputs, fitted weights or quote data. Tests of the adapter use synthetic fixtures, including the original notebook feature implementation and architecture; actual saved-checkpoint parity is checked when you run your export. This update makes no claim about your model's returns.

## Quick start (macOS/Linux)

```bash
cd occudo_replay
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser. Click **Start replay**. Choose 120× or 300× speed. Switch symbols; watch the best bid, ask, midpoint, buy/sell fills, order tape, model decisions, inventory and gross/net P&L. Stop and restart to compare settings. Changes to controls take effect on the next replay. On Windows activate with `.venv\Scripts\activate` in Command Prompt instead.

## Architecture

```
WRDS NBBO snapshots (5 s) / raw quotes after explicit preprocessing
       ↓ chronological time-group replay
Causal per-symbol history + optional multi-symbol context
       ↓ model adapter: prediction (60s midpoint log return, bps)
Cost-aware threshold / inventory / one-minute decision clock
       ↓ order intent
Simulated marketable IOC, latency + next observed quote, size cap
       ↓ fills and fees
Portfolio accounting, audit logs, sensitivity analysis
       ↓
WebSocket → local browser dashboard; CLI → CSV/JSON evidence
```

### Relationship to the existing prediction work
The V8 notebook uses 60 consecutive 5-second feature rows, one-minute endpoint stride, and `10000 * log(mid(t+60s)/mid(t))`. March is screening and April is development comparison in V8; the wider plan uses Jan–Apr training, May validation, June locked testing. The latest notebook may have different experiment splits or features. Freeze the actual final model, feature order, training-fitted preprocessing, and thresholds before replay. July 2024 onward is a proposed new holdout, not confirmed unused. Do not use June or July to tune strategy if reporting either as untouched. Use July development only if explicitly relabeling it and moving the execution holdout later.

### Connect your actual WRDS data
Use the same quote extraction and right-edge/as-of 5-second snapshot convention as your research notebook. Input is CSV or Parquet (`pip install pyarrow`). Required schema:

```
timestamp,symbol,bid,ask,bid_size,ask_size
2024-07-08T09:30:00-04:00,AAPL,225.10,225.12,300,400
```

The timestamp must represent the moment the quote is observable. Naive timestamps are interpreted as America/New_York; timezone-aware ISO timestamps preferred. `bid_size`/`ask_size` must be **shares**. If verified source sizes are in 100-share lots, set multiplier 100; do not guess. Common column aliases are accepted. Export regular-session observations only. Invalid prices, crossed quotes, negative/nonfinite sizes, duplicates and off-session quotes are rejected. Do not blindly forward-fill across gaps; run the original notebook's quote validity/staleness policy before export. The simulator strips every non-quote field (including labels). Data is loaded in memory; use one/few days for the dashboard. Full sessions or raw quote files can be large. July 4 is not a trading day; use actual session data, not invented timestamps. The raw WRDS schema and entitlements must be checked through your institutional account; no data has been downloaded here.

```bash
export HFT_DATA=/absolute/path/july_quotes.parquet
export HFT_SIZE_MULTIPLIER=1
export HFT_MIN_DATE=2024-07-01
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

## Swap models without touching execution
### A. Recommended first integration: frozen forecast tape
This is a reproducible execution experiment with the actual notebook's forecasts. Generate predictions for **July or later** using frozen weights and frozen preprocessing, no target-based eligibility filter on new dates, and strictly causal features. The model must not use later rows, future labels, full-day statistics unavailable at the endpoint, or refit scalers on July. For cross-stock features, align only as-of quotes. Forecasts must be out-of-sample; this framework cannot establish upstream provenance automatically.

In the notebook, after you obtain aligned predictions in basis points:

```python
# Put this project on the notebook's Python path first.
from hft.export import export_forecasts
export_forecasts(endpoint_metadata, predictions_bps, 'july_forecasts.csv',
                 timestamp_col='timestamp', symbol_col='symbol')
```

Change column names to match the actual notebook. The exporter intentionally excludes labels. Output has `timestamp,symbol,prediction_bps,available_at`; timestamps must have timezone. `available_at` is a logical as-of timestamp, not a fabricated measured inference latency. Tape predictions are accepted only at their exact endpoint, if available then. Delayed forecasts are conservatively skipped; real compute delays can be included in configured execution latency. Default decisions are on whole-minute boundaries; if your notebook uses :55 endpoints set `decision_phase_s=55` via JSON/CLI. The dashboard currently uses phase zero; align tape timestamps or edit the server config defaults (do not shift timestamps to fake availability).

```bash
export HFT_MODEL=tape:/absolute/path/july_forecasts.csv
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
python -m hft.cli --data "$HFT_DATA" --model "$HFT_MODEL" --out runs/july
```

Tape mode replays precomputed predictions, not actual live model inference. Present it accurately.

### B. Actual on-replay inference (any model)
Write `my_adapter.py` in project root. It must export a factory returning a model with `name` and `predict(symbol, history)` returning a scalar forecast in bps or `None` when not ready. History is chronological, bounded, same-session, no future data. For stock-aware/market-context models implement `predict_context(symbol, histories)` to receive each symbol's as-of history; it takes precedence. Adapter is responsible for contiguous windows, stale quotes, exact feature order, stock embedding IDs, preprocessing, time-of-day historical stats and checkpoint output conversion. `Config.history_rows` defaults to 240; increase for longer lookbacks. For day-level or overnight features, supply an explicitly precomputed as-of state in your adapter; the engine resets histories daily. Model inference wall time is measured and logged but not automatically mapped to historical execution time.

`hft.models.SequenceAdapter` accepts a feature builder, inference callable, feature names, and window size. See `examples/custom_model.py` (illustrative, not actual V8 features). For PyTorch the callable should load trusted weights once, call `eval()` and `torch.inference_mode()`, apply the checkpoint's frozen scalers/clipping and return a scalar bps prediction. For sklearn/XGBoost, implement the same contract and load trusted model artifacts once. Install the relevant dependency separately.

```bash
export HFT_MODEL=my_adapter:create
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

**Checkpoint caveat:** the notebooks' native `predict_checkpoint` checks the original bundle fingerprint; it is a reproducibility routine, not future-date deployment. Do not bypass it. The new V10 adapter is a separate inference implementation with frozen architecture/scalers, original feature-source verification and a parity gate. Its exporter is scoped to the recorded development folds. A later-period study still needs a separately validated data path and untouched dates; do not merely change the V10 end-date guards.

## Batch experiments

```bash
python -m hft.cli --out runs/demo
python -m hft.cli --data july.csv --model tape:july_forecasts.csv \
  --config examples/config.json --out runs/july
python -m hft.sweep --data july.csv --model tape:july_forecasts.csv
```

Outputs: `orders.csv`, `fills.csv`, `predictions.csv`, `equity.csv`, `summary.json`, sensitivity CSV. Configurable entry buffer, order latency, fee/share, slippage, order size, displayed-size participation, maximum position, maximum gross exposure, short permission, decision cadence and phase. Sensitivity grid is diagnostic, not holdout parameter selection. Use fixed forecasts (tape mode) for exact forecast comparability; rerunning a deterministic adapter also works. The synthetic momentum baseline is intentionally only a smoke test.

## How execution works
- Forecast > estimated round-trip spread + fees + slippage + edge buffer → buy; symmetric negative forecast → short if permitted. Otherwise hold. Return in basis points, not probability.
- One position/order per symbol. No repeated opening/closing every five seconds. Entry expires at the forecast's original 60-second horizon; the first observed quote at/after expiry submits the exit, which then executes on a later eligible quote. Partial exits are retried; partial entries are not chased. No guaranteed holding-time precision.
- Each order is submitted at an observed quote; fill occurs on the first **later** quote at or after the latency deadline, not at an invented interpolated price. Marketable buys cross the ask, sells cross the bid, plus configured adverse slippage. IOC size is capped by displayed liquidity × participation and risk limits. Unfilled quantity cancels; no invented deep-book liquidity. Long/short P&L and fees are tracked.
- Gross P&L is the same fill quantities/times priced at midpoint, before fees. Net P&L uses modeled execution prices and fees. Their difference is an execution-cost counterfactual, not a separate optimal strategy.
- Closing buffer uses the known replay-session endpoint (for full sessions this should match the scheduled close; for a demo slice its end is treated as a predeclared stop). This is a simulation configuration, not future price information. An incomplete real session must be labeled as a slice. Closing positions still requires a later eligible quote and liquidity; residual exposure is flagged, not fabricated away. Crossing a session with unclosed inventory fails closed. Short borrow/locate and cash margin constraints are not modeled; max gross is a simplified risk limit.
- 5-second data cannot distinguish 1 ms from 10 ms when both map to the same next observation. Use seconds-scale sensitivity for current data; acquire event-level NBBO for finer execution research. Even event-level NBBO cannot establish actual fills, queue priority, route latency or hidden liquidity. No passive limit-order fill claims. No exchange calendar/holiday database or venue-specific matching model is included; use properly filtered known sessions. Quotes and liquidity between observations are unknown.
- Annualized daily Sharpe only appears for at least two sessions with nonzero return variation; too few days are not meaningful. Drawdown is dollar peak-to-trough, returns are on starting simulated capital. P&L is mark-to-mid until inventory is flat. Fill rate is orders with any fill / submitted orders; share-fill rate counts requested versus executed shares.

## Suggested sponsor presentation
1. Show prediction target and chronological split. Explain why July was reserved (after verifying no previous use).
2. Start a 120× replay. Watch one-minute forecasts and cost threshold decisions alongside the market.
3. Point to a buy/short and delayed fill, then exit at horizon. Explain spread, modeled liquidity and fill uncertainty.
4. Show gross vs net performance. If negative, report it; do not cherry-pick a winning day or synthetic profits.
5. Restart with a different latency/cost assumption and compare. Clarify that sub-second settings collapse to the same 5-second observation grid.
6. Show adapter contract: replace the model, not the trading engine. Present a frozen multi-day summary separately from illustrative demo.

## Verification
`python -m pytest -q` covers quote validation, labels stripped, causal history, cross-symbol as-of state, tape availability, exact accounting, long/short constraints, no same-tick fills, latency quantization, partial IOC, zero liquidity, fee impact, position limits, perturbation of future prices and export alignment. V10 tests add schema/time/unit conversion, calibration, artifact integrity, bundle CLI/WebSocket integration, architecture/scaling, causal feature windows and checkpoint export. Install `requirements-v10.txt` to exercise optional checkpoint/Parquet tests. Set `V10_NOTEBOOK` to the path of the original training notebook to run the source-reference integration tests; those tests extract definitions and use synthetic weights/data, never train or connect to WRDS. Actual saved weights and market data remain on your Drive and are validated by the exporter when you use them.
