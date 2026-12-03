# Occudo Execution Lab — trading replay visualizer

**Columbia × Occudo P041 · IEOR 4511**

The forecasting models in this repo predict how much a stock's price will move over the next 60 seconds. A good forecast does not automatically make money. Execution Lab shows what happens when you trade on those forecasts. It replays historical market quotes and feeds them to a model one moment at a time. It then decides whether each forecast is big enough to beat trading costs, simulates the orders and fills, and tracks the portfolio's profit and loss (P&L). The browser dashboard shows all of this live, and a command-line tool produces the same results as CSV and JSON files.

> **This is a simulator.** It has no broker connection, sends no real orders and needs no API keys. Its results are research estimates, not evidence that a strategy makes money.

---

## Contents

1. [What does it do, in one picture?](#1-what-does-it-do-in-one-picture)
2. [Quick start](#2-quick-start)
3. [Using the dashboard](#3-using-the-dashboard)
4. [The trading strategy](#4-the-trading-strategy)
5. [Trading costs](#5-trading-costs)
6. [How orders are executed](#6-how-orders-are-executed)
7. [Risk limits and the end of the day](#7-risk-limits-and-the-end-of-the-day)
8. [How P&L and other metrics are calculated](#8-how-pl-and-other-metrics-are-calculated)
9. [Plugging in models and data](#9-plugging-in-models-and-data)
10. [Command-line tools](#10-command-line-tools)
11. [Settings reference](#11-settings-reference)
12. [What we found with V10](#12-what-we-found-with-v10)
13. [Limitations: what this cannot tell you](#13-limitations-what-this-cannot-tell-you)
14. [FAQ](#14-faq)
15. [Project layout](#15-project-layout)

---

## 1. What does it do, in one picture?

```
Historical quotes (best bid / best ask + displayed sizes, every 5 seconds)
        │  replayed in time order: the model only ever sees the past
        ▼
Model forecast: "the midpoint will move +X basis points in the next 60 s"
        │  once per minute, per stock
        ▼
Cost check:  is |X| > spread + fees + slippage + safety buffer ?
        │  yes → BUY (forecast up) or SHORT (forecast down);  no → HOLD
        ▼
Simulated market order: fills at the NEXT quote, at the ask (buy) or the bid (sell),
limited to a share of the size shown at the best price
        │
        ▼
Hold for 60 s (the forecast horizon), then close the position the same way
        │
        ▼
Portfolio accounting: cash, positions, fees, gross vs. net P&L, drawdown
        │
        ├──► Live browser dashboard (WebSocket)
        └──► CSV / JSON files for analysis (command-line tool)
```

**Units used throughout:**
- **bps (basis points):** 1 bp = 0.01%. A 1 bp move on a $200 stock is 2 cents.
- **Midpoint ("mid"):** (best bid + best ask) / 2.
- **Spread:** best ask − best bid.
- **Forecast:** `10000 × log(mid 60 s later / mid now)`, the predicted 60-second midpoint return in bps. This is the target the research models are trained on.

---

## 2. Quick start

Requires Python 3.10 or newer (developed on 3.11). Run these commands from this `visualizer/` folder.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q                  # optional: run the test suite
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** and click **Start replay**.

With no data configured, the dashboard runs on **synthetic** quotes (three made-up stocks, 50 minutes) and uses a simple **momentum** model as a stand-in. These runs are clearly labeled SYNTHETIC. They check that everything works and are not market evidence.

### Running on the real V10 forecasts

The real data bundle is **not in this repo.** It contains WRDS TAQ quotes, which cannot be redistributed under the WRDS license, and the repo is public. If you have WRDS access, export a bundle with the [V10 guide](docs/V10_INTEGRATION.md) or the [Colab notebook](notebooks/Connect_V10_to_Execution_Lab.ipynb). You can also get one from a teammate privately. Unzip it into `visualizer/data/`, which git ignores, and run:

```bash
unset HFT_DATA HFT_MODEL HFT_SIZE_MULTIPLIER HFT_MIN_DATE
export HFT_BUNDLE="$PWD/data/v10_replay_bundle"
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

A bundle is a folder containing:

| File | What it is |
|---|---|
| `quotes.csv` | `timestamp, symbol, bid, ask, bid_size, ask_size` every 5 s (sizes in shares, times in UTC) |
| `forecasts.csv` | `timestamp, symbol, prediction_bps, available_at`, the model's saved forecasts. **No target labels.** |
| `config.json` | Execution settings (see [§11](#11-settings-reference)) |
| `manifest.json` | Provenance: which model, fold, seed and dates were used, warnings, and SHA-256 checksums of every file |
| `calibration.json` | (optional) The frozen March calibration factor used to scale forecasts |

The loader checks the checksums and refuses a bundle that has been edited by hand.

---

## 3. Using the dashboard

**Controls (top bar)**

| Control | What it changes |
|---|---|
| Replay speed | 30× / 120× / 300× / 1000× real time. At 120×, one trading minute takes 0.5 s. |
| Replay model | *Supplied model* (the forecasts as exported) or *Raw comparison (derived)*, which removes the March calibration scaling. This appears only for calibrated bundles; see [§12](#12-what-we-found-with-v10). |
| Latency (ms) | Delay between deciding to trade and the order reaching the market |
| Edge buffer (bps) | Extra margin a forecast must clear beyond costs before trading |
| Fee ($/share) | Commission/exchange fee charged on every share bought or sold |
| Slippage (bps) | Extra adverse price movement assumed on every fill |
| Shares/order | Order size |

Changes take effect when you press **Start replay**. To compare settings, stop, change them and start again.

**Panels**

- **Headline metrics:** equity, net and gross P&L, fees, drawdown, fills and other summary numbers.
- **Best bid / midpoint / best ask & simulated fills:** the price chart for the stock chosen in the dropdown. Green dots are buys and red dots are sells, drawn at the actual fill price.
- **Gross (blue) vs net (green) P&L:** the gap between the two lines is what trading costs took (see [§8](#8-how-pl-and-other-metrics-are-calculated)).
- **Model decisions:** every forecast with its cost hurdle, the *margin* (forecast size minus hurdle) and the action taken (BUY / SELL / HOLD).
- **Order and execution tape:** every order, fill, partial fill and cancellation, with the reason and the delay.
- **Inventory:** current positions per stock.
- **Provenance:** for real bundles, which model, fold and period you are watching, plus the bundle's warnings.

---

## 4. The trading strategy

The strategy is deliberately simple. The aim is to test whether the *forecast* is usable after costs, not to build a clever trading system on top of it.

**Every 60 seconds, for each stock:**

1. Ask the model for its 60-second forecast `p` (in bps). If it has no opinion yet (for example, not enough history), skip.
2. Compute the **round-trip cost** `c` for this stock right now ([§5](#5-trading-costs)).
3. If we are **flat** (no position, no pending order) **and** `|p| > c + edge_buffer`:
   - `p > 0` → **BUY** `quantity` shares.
   - `p < 0` → **SHORT** `quantity` shares (only if `allow_short` is on; it is on by default).
4. Otherwise → **HOLD**.

**Exiting:** 60 seconds after the entry order was sent (the forecast horizon), the engine sends a market order to close the whole position. Positions are closed at the horizon even if the price has gone against them. There are no stop-losses or profit targets.

**Things the strategy deliberately does *not* do:**
- No adding to positions, scaling in or pyramiding. Each stock has at most one position and one pending order at a time.
- No forecasts every 5 seconds. Decisions follow a one-minute clock (`decision_s = 60`) because that is the model's prediction stride, and trading every 5 seconds would mostly pay spread repeatedly.
- No position sizing by forecast strength. Every trade is the same `quantity`.
- No limit orders or market making. All orders are marketable (they cross the spread). We have no data on queue position, so we can't credibly simulate passive fills.
- No chasing. If an entry order fills only partly, the remainder is cancelled and not re-sent.

**Why a cost threshold?** A forecast of +0.3 bps is worthless if buying and later selling costs 2 bps. The threshold ensures the engine trades only when the *predicted* move exceeds the *known* cost of trading. Even then, a trade profits only if the forecast turns out to be right.

---

## 5. Trading costs

Every trade loses money to costs, even with perfect timing. The engine models three kinds of cost and adds them up as a **round-trip cost** in bps, the cost of getting in *and* out:

```
round_trip_cost_bps =  spread / mid × 10000              ← cross the spread (half in, half out)
                     + 2 × fee_per_share / mid × 10000   ← pay fees on entry and exit
                     + 2 × slippage_bps                  ← assumed extra adverse movement each side
```

**Entry hurdle** = `round_trip_cost_bps + threshold_bps` (the edge buffer).

### Worked example (real quote, AAPL, 1 Apr 2024, 09:30:05 ET)

| | |
|---|---|
| Bid / ask | $171.14 / $171.16 → spread $0.02, mid $171.15 |
| Spread cost | 0.02 / 171.15 × 10000 = **1.17 bps** |
| Fees | 2 × $0.003 / 171.15 × 10000 = **0.35 bps** |
| Slippage | 2 × 0 = **0 bps** (default) |
| Round-trip cost | **1.52 bps** |
| + Edge buffer | 0.5 bps |
| **Hurdle** | **≈ 2.0 bps.** The model must predict a move bigger than ±2 bps in 60 s to trade. |

For 100 shares, that is roughly $2 of spread plus $0.60 of fees per round trip.

### Why do costs differ by stock?

Spread in bps = spread in dollars / price. A $0.01 spread on a $500 stock (0.2 bps) is far cheaper than a $0.01 spread on a $30 stock (3.3 bps). Fixed per-share fees likewise cost more, in bps, on cheaper stocks. Low-priced or wide-spread stocks therefore need much larger forecasts to trade.

### Default cost assumptions

| Setting | Default | Meaning |
|---|---|---|
| `fee_per_share` | $0.003 | Typical exchange/broker fee scale for removing liquidity. Adjust it to your assumption. |
| `slippage_bps` | 0 | Fills happen exactly at the observed bid/ask. Raise it to stress-test. |
| `threshold_bps` | 0.5 | Safety margin on top of costs |

Borrow fees for short selling, market impact beyond the displayed size, and financing costs are **not** modeled.

---

## 6. How orders are executed

This is the most important part to understand, because it is where simulated results most often turn out unrealistically good. The engine follows these rules:

1. **Orders are sent at an observed quote time** `t`.
2. **No same-instant fills.** An order can only fill on a **later** quote, at or after `t + latency`. The data comes in 5-second snapshots, so with any latency below 5 s the fill happens at the **next snapshot, 5 seconds later**. This is why the dashboard shows fill delays of about 5000 ms even when latency is 10 ms.
3. **Price.** Buys pay the **ask**, sells receive the **bid**, at the quote where the fill happens (not the one where the order was sent), plus any configured slippage:
   - buy price = `ask × (1 + slippage_bps/10000)`
   - sell price = `bid × (1 − slippage_bps/10000)`
4. **Size is limited by displayed liquidity.** At most `participation` (default 25%) of the size shown at the best price can be filled. For example, if 400 shares are on the ask, a buy fills at most 100. Entries are also capped by the position and gross-exposure limits ([§7](#7-risk-limits-and-the-end-of-the-day)).
5. **Orders are immediate-or-cancel (IOC).** Whatever can fill fills; the rest is cancelled. Liquidity is never invented from deeper in the book.
6. **Timeout.** If no usable quote arrives within `execution_timeout_s` (15 s) after the order becomes eligible, it is cancelled.
7. **Exits are retried.** If a closing order fills only partly or is cancelled, the engine sends a new exit order at the next quote until the position is flat.
8. **Fees** = `shares filled × fee_per_share`, charged on every fill.

The order tape shows each order's status: `submitted`, `filled`, `partial_ioc`, or a cancel with its reason (`no displayed liquidity / risk capacity`, `execution timeout`, `closing buffer`, `session boundary`).

**Why the delay matters:** when the model is right, the price often starts moving right away. Filling 5 seconds later at the then-current ask means part of the predicted move may already be gone. The simulation charges you for that delay, which is realistic.

---

## 7. Risk limits and the end of the day

| Limit | Default | What it does |
|---|---|---|
| `quantity` | 100 shares | Size of each entry order |
| `max_position` | 100 shares | Largest absolute position per stock |
| `max_gross` | $100,000 | Largest total \|position\| × price across all stocks. New entries are shrunk to fit. |
| `starting_cash` | $100,000 | Starting capital; returns are measured against it |
| `allow_short` | true | Whether negative forecasts may open short positions |

**End of day:**
- In the last `close_buffer_s` (120 s) before the 16:00 ET close, or near the end of the replayed data, the engine stops opening trades, cancels pending entries and closes all positions.
- Every day starts flat. Price history is reset each morning, so nothing carries over from the previous session.
- If a position still can't be closed by the end of a day (for example, no liquidity), the replay **stops with an error** rather than quietly carrying it over or pretending it was closed.

Margin requirements and short-sale locates are not modeled; `max_gross` is a simplified stand-in for them.

---

## 8. How P&L and other metrics are calculated

**Net P&L** = equity − starting cash, where equity = cash + Σ (position × current mid). It uses the real fill prices (bid/ask + slippage) and subtracts fees. **This is the number that matters.**

**Gross P&L** uses the *same trades at the same times and sizes*, but priced at the **midpoint** with **no fees**. It shows how much the forecast was worth before any trading friction.

**Execution cost** = gross P&L − net P&L: the total paid in spread, slippage and fees.

> A common pattern: gross P&L is positive (the forecasts had *some* directional skill) but net P&L is negative (the skill was smaller than the cost of acting on it). The dashboard's blue and green lines make this gap visible.

| Metric | Definition |
|---|---|
| Realized P&L (before fees) | Profit locked in by closed trades, at fill prices |
| Unrealized P&L | Mark-to-mid profit on open positions |
| Drawdown / max drawdown | Dollar drop from the highest equity reached so far / the worst such drop |
| Turnover | Total dollar value traded |
| Fill rate | Orders with any fill ÷ orders sent |
| Share fill rate | Shares filled ÷ shares requested (shows the effect of the liquidity cap) |
| Mean fill latency | Average time from sending to filling (≈ 5000 ms on 5-second data) |
| Return % | Net P&L ÷ starting cash |
| Daily Sharpe (annualized) | Calculated only with ≥ 2 trading days and non-zero variation; otherwise blank. One day is not enough to compute a meaningful Sharpe. |
| Open inventory | Whether any position is still open at the end |

---

## 9. Plugging in models and data

The execution engine never changes when you swap models. A model only needs to produce a number: the 60-second forecast in bps.

### Built-in model options (`HFT_MODEL` or `--model`)

| Spec | What it is |
|---|---|
| `momentum` | Demo baseline: 0.65 × the last 60 s of midpoint return. **For smoke tests only.** |
| `zero` | Always forecasts 0 → never trades. Use it as a sanity check. |
| `tape:/path/forecasts.csv` | Replays pre-computed forecasts (`timestamp, symbol, prediction_bps, available_at`). A forecast is used only at its exact timestamp and only if `available_at ≤ timestamp`. |
| `my_module:create` | Your own Python model (below) |

### Ways to connect the V10 model

| Mode | What happens during replay | Needs |
|---|---|---|
| **Saved forecasts** (bundle `mode: forecasts`) | Reads the V10 run's saved predictions at their original timestamps | A completed V10 run + quote cache |
| **Checkpoint** (bundle `mode: checkpoint`) | Actually runs the V10 neural network (GRU + pressure head + stock embedding) at each decision, on pre-computed causal features. Checks that its output matches the saved predictions before exporting. | Above + `checkpoint.pt` + `pip install -r requirements-v10.txt` (PyTorch) |

Step-by-step: [docs/V10_INTEGRATION.md](docs/V10_INTEGRATION.md).

### Writing your own model

Create a Python file with a factory function that returns an object with a `name` and a `predict` method:

```python
# my_adapter.py
class MyModel:
    name = "My model"
    def predict(self, symbol, history):
        # history: DataFrame of this stock's past quotes (timestamp, bid, ask, bid_size, ask_size),
        # oldest first, same day only, never including the future.
        # Return the 60-s forecast in bps, or None if not ready.
        ...

def create():
    return MyModel()
```

```bash
export HFT_MODEL=my_adapter:create
```

- If your model uses **other stocks** as context, implement `predict_context(symbol, histories)`, where `histories` maps each symbol to its past quotes. It takes priority over `predict`.
- For sequence models, `hft.models.SequenceAdapter(feature_builder, infer, feature_names, steps=60)` handles windowing for you; see [examples/custom_model.py](examples/custom_model.py).
- History holds the last `history_rows` (240 = 20 minutes) snapshots per stock. Raise it for longer lookbacks.
- To export forecasts from a notebook, use `hft.export.export_forecasts(metadata, predictions_bps, "forecasts.csv")`.

### Using your own quote data (`HFT_DATA`)

CSV or Parquet with `timestamp, symbol, bid, ask, bid_size, ask_size`. Common WRDS column names (`sym_root`, `best_bid`, `best_asksiz`, …) are recognized automatically.

- Timestamps without a timezone are read as New York time.
- Sizes must be in **shares**. If your source uses 100-share lots, set `HFT_SIZE_MULTIPLIER=100`.
- Regular hours only (09:30–16:00 ET, weekdays). Crossed quotes, non-positive prices, negative sizes and duplicates are **rejected**, not silently fixed.
- Any column other than those six (for example a target label) is dropped before the model sees anything, so labels cannot leak into the replay.
- Outside bundle mode, data before `HFT_MIN_DATE` (default 2024-07-01) is filtered out to protect earlier research periods.

---

## 10. Command-line tools

All commands are run from `visualizer/`. Each writes files you can open in pandas or Excel.

**Single run**
```bash
python -m hft.cli --out runs/demo                                  # synthetic demo
python -m hft.cli --bundle data/v10_replay_bundle --out runs/v10   # real V10 bundle
python -m hft.cli --data quotes.csv --model tape:forecasts.csv --config examples/config.json --out runs/mine
```
Outputs: `orders.csv`, `fills.csv`, `predictions.csv` (every decision with forecast, cost and action), `equity.csv` (portfolio at every snapshot) and `summary.json` (all metrics + config + provenance).

**Diagnostics:** why did (or didn't) the model trade?
```bash
python -m hft.diagnostics --bundle data/v10_replay_bundle --out runs/v10_diag --compare-raw
```
Outputs `signal_diagnostics.csv` (each forecast vs. its hurdle), `by_symbol.csv`, `by_hour.csv`, `summary.json` (forecast-size and hurdle percentiles, how many passed the gate) and a full replay per variant under `supplied/` and `derived_raw/`.

**Sensitivity sweep:** the same forecasts under different cost/latency assumptions
```bash
python -m hft.sweep --data quotes.csv --model tape:forecasts.csv --out runs/sensitivity.csv
```
Grid: latency {0, 10, 5000, 10000 ms} × fee {$0, $0.003} × edge buffer {0, 0.5 bps}. Use it to see how fragile results are, **not** to pick the best settings on your test data.

---

## 11. Settings reference

Set these in `config.json` (bundle), `--config file.json` (CLI) or the dashboard controls.

| Setting | Default | Meaning |
|---|---|---|
| `horizon_s` | 60 | Forecast horizon / holding period. Fixed at 60 to match the research target. |
| `decision_s` | 60 | Seconds between decisions per stock |
| `decision_phase_s` | 0 | Offset of the decision clock (e.g. 55 to decide at :55) |
| `history_rows` | 240 | Past snapshots kept per stock for the model (≥ 60) |
| `latency_ms` | 10 | Order delay; fills happen at the first quote at or after this delay |
| `fee_per_share` | 0.003 | $ per share on every fill |
| `slippage_bps` | 0 | Adverse price adjustment per fill |
| `threshold_bps` | 0.5 | Edge buffer on top of round-trip cost |
| `quantity` | 100 | Shares per entry |
| `participation` | 0.25 | Max fraction of displayed size you can take (0–1] |
| `max_position` | 100 | Max \|shares\| per stock |
| `max_gross` | 100000 | Max total \|exposure\| in $ |
| `starting_cash` | 100000 | Starting capital |
| `allow_short` | true | Allow short entries |
| `execution_timeout_s` | 15 | Cancel unfilled orders after this |
| `close_buffer_s` | 120 | Stop entering and flatten this many seconds before 16:00 ET |

---

## 12. What we found with V10

We exported one development day: **1 April 2024, 12 stocks** (AAPL, AMZN, BAC, GOOG, GOOGL, GS, JPM, META, MS, MSFT, NVDA, WFC). The forecasts come from the V10 `short_control` model, seed 42, `april_refit` fold, with the frozen March calibration. That gave 3,078 forecasts and 55,398 quotes, run with the default settings.

| | Supplied (calibrated) forecasts | Derived raw forecasts (÷ calibration α = 0.313) |
|---|---|---|
| Median \|forecast\| | 0.01 bps | 0.03 bps |
| 99th percentile \|forecast\| | 0.55 bps | 1.75 bps |
| Median entry hurdle | 1.94 bps | 1.94 bps |
| Forecasts clearing the hurdle | **0** | 8 |
| Trades (fills) | **0** | 19 |
| Gross P&L | $0 | +$63.75 |
| Net P&L | $0 | **−$21.45** |
| Execution cost | $0 | $85.20 |

**What this means:**
- The calibrated V10 forecasts are almost always **far smaller than the cost of trading**. At default settings the strategy never trades, and that is the correct result, not a bug. The March calibration shrinks forecasts toward zero (α ≈ 0.31), because that is what minimizes prediction error, but it also makes them too small to trade on.
- Undoing the calibration lets a handful of trades through. They made a little money before costs (+$64) but lost money after costs (−$21).
- This is **one day of development data**. It is not a held-out test and says nothing statistically about profitability. It shows how the gap between forecast accuracy and tradable edge can be measured.

> The "Raw comparison (derived)" mode divides the saved forecasts by α in memory. It does not rerun the model, so it only approximates the original uncalibrated predictions.

---

## 13. Limitations: what this cannot tell you

- **5-second snapshots hide everything in between.** We don't see quotes, trades or liquidity between snapshots. Any latency from 1 ms to 4,999 ms gives the same result. Sub-second latency research needs event-level data.
- **Fills are modeled, not real.** Even with perfect data, we cannot know queue priority, hidden liquidity, routing delays or our own market impact. Real fills would likely be somewhat worse.
- **Top of book only.** Orders larger than the displayed size are cut down, never filled deeper in the book.
- **Saved forecasts exist only where the research target was valid.** In forecast mode, minutes the research pipeline dropped (for example, because the future price was missing) have no forecast, which a live system would not know ahead of time. Checkpoint mode evaluates every eligible minute instead.
- **Development periods are not a test.** V10's March/April folds were used during model development. A real out-of-sample claim needs untouched dates with frozen models and settings.
- **Not modeled:** short borrow/locate costs, margin, exchange holidays or venue-specific matching, and taxes.
- **Inference time is logged but not charged.** How long the model takes to compute is recorded, but you must add it to `latency_ms` yourself if it matters.

---

## 14. FAQ

**Does this place real trades?**
No. It has no broker connection, credentials or network calls beyond your own browser talking to your own laptop.

**Why does the dashboard show 0 trades?**
Almost certainly because no forecast exceeded its hurdle. Check the *Margin* column in Model decisions: negative means the forecast was smaller than the cost. Try the raw comparison, a lower edge buffer or zero fees to see how close forecasts come. Remember that lowering costs below reality makes the result less realistic.

**Why are fill delays ~5000 ms when I set 10 ms latency?**
The data arrives every 5 seconds, and an order can't fill on the same snapshot it was sent on, so the earliest fill is the next snapshot.

**Why is gross P&L higher than net P&L?**
Gross values trades at the midpoint with no fees; net uses the real bid/ask and fees. The difference is your trading cost.

**Can the model see the future?**
No. Quotes are fed in time order; the model receives only past rows of the same day; label columns are stripped on load; forecast tapes are used only when `available_at ≤` the current time; and tests check that changing future prices doesn't change past decisions.

**Why only one position per stock and a fixed 60-second hold?**
The research model predicts exactly one thing: the 60-second return. Holding for exactly that horizon tests the forecast as it was trained. Fancier position management would mix up model quality with strategy design.

**Why market orders instead of limit orders?**
We don't know where a limit order would sit in the queue, so any passive-fill simulation would be guesswork. Market orders give a conservative, checkable cost.

**Can I use a different holding period?**
Not currently. `horizon_s` is fixed at 60 to match the research target. A different horizon needs a model trained for it.

**Can I run several days?**
Yes. Load a multi-day file or bundle. Each day starts flat. Keep the dashboard to one or a few days, because everything is held in memory; use the CLI for longer runs.

**Is the synthetic demo's profit meaningful?**
No. The synthetic prices are generated with built-in momentum, which the momentum demo model is designed to exploit. It only checks that everything works.

**Where is the data?**
Not in git, because of WRDS licensing. See [Quick start](#running-on-the-real-v10-forecasts).

---

## 15. Project layout

```
visualizer/
├── hft/
│   ├── engine.py        # Strategy, cost hurdle, order/fill simulation, accounting  ← the core
│   ├── models.py        # Model interface + momentum / zero / forecast-tape / SequenceAdapter
│   ├── data.py          # Quote loading, validation, synthetic data
│   ├── bundle.py        # V10 replay bundle loader (checksums, calibration, alignment checks)
│   ├── server.py        # FastAPI server + WebSocket that streams the replay to the dashboard
│   ├── cli.py           # Batch replay → CSV/JSON
│   ├── diagnostics.py   # Forecast-vs-hurdle analysis and raw comparison
│   ├── sweep.py         # Latency/fee/buffer sensitivity grid
│   ├── export.py        # Helper to export forecasts from a notebook
│   ├── v10_bridge.py    # Builds bundles from V10 run outputs
│   └── v10_model.py     # Rebuilds the V10 network for checkpoint mode
├── static/index.html    # The dashboard (single file, no build step)
├── examples/            # Example config, custom model, export scripts
├── notebooks/           # Colab notebook for connecting V10
├── docs/
│   ├── V10_INTEGRATION.md   # Step-by-step V10 export guide
│   ├── VALIDATION_V10.md    # What the V10 integration was validated against
│   └── TECHNICAL_NOTES.md   # Detailed design notes and caveats
└── tests/               # pytest suite: causality, accounting, fills, limits, bundle integrity
```
