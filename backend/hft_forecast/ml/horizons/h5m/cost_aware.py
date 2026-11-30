"""Causal cost-aware selection and a fixed-share, overlapping-sleeve quote replay.

Research entry point; never fits a model, connects to WRDS or changes the shared engine.
All reported portfolio PnL is in bps of fixed reference capital, not bps per trade.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from hft_forecast.ml.horizons.h5m.signal_decay import bootstrap_indices, utc_frame

Array = NDArray[np.float64]
KEYS = ["timestamp", "instrument_id"]


@dataclass(frozen=True)
class StrategySpec:
    """One pre-specified rule; unfilled slots always remain cash."""

    name: str
    kind: str
    liquidity: float = 1.0
    threshold: float = 1.0


def strategies() -> list[StrategySpec]:
    """Return all requested rules and the explicitly state-aware threshold controls."""
    return [
        StrategySpec("original", "original"),
        StrategySpec("cost_adjusted", "adjusted"),
        StrategySpec("covers_cost", "positive"),
        StrategySpec("spread_50pct", "original", 0.5),
        StrategySpec("spread_25pct", "original", 0.25),
        *[StrategySpec(f"threshold_{k:g}", "threshold", threshold=k) for k in (0.5, 1, 1.5, 2)],
        *[StrategySpec(f"incremental_{k:g}", "incremental", threshold=k) for k in (0.5, 1, 1.5, 2)],
    ]


def incremental_cost_bps(
    proposed: Array, expiring: Array, current: Array, mid: Array, half_spread: Array
) -> Array:
    """Incremental entry fee vs no new sleeve, plus its estimated exit fee.

    Everything is known at the decision: scheduled expiry shares and current quotes.
    This is a cost estimate, not the fee eventually charged at the delayed fill.
    """
    baseline = current - expiring
    delta_base = baseline - current
    delta_new = baseline + proposed - current
    extra_fee = (np.abs(delta_new) - np.abs(delta_base) + np.abs(proposed)) * half_spread
    denominator = np.abs(proposed) * mid
    return np.divide(
        np.maximum(extra_fee, 0) * 1e4,
        denominator,
        out=np.full_like(mid, np.inf),
        where=denominator > 0,
    )


def choose_weights(
    forecast_bps: Array,
    mid: Array,
    half_spread: Array,
    spec: StrategySpec,
    *,
    current: Array | None = None,
    expiring: Array | None = None,
    hold: int = 5,
    min_names: int = 10,
) -> Array:
    """Select a new sleeve using only decision-time inputs and known holdings.

    Standard thresholds use FULL quoted spread. Both sides have a 50% slot budget;
    the cash-only or one-sided result is allowed and is reported as such.
    """
    from scipy.optimize import linear_sum_assignment

    if spec.kind not in {"original", "adjusted", "positive", "threshold", "incremental"}:
        raise ValueError(f"Unknown strategy kind {spec.kind}")
    if not 0 < spec.liquidity <= 1 or spec.threshold < 0 or hold < 1:
        raise ValueError("Invalid liquidity, threshold or holding period")
    out = np.zeros_like(mid)
    valid = np.flatnonzero(np.isfinite(forecast_bps))
    if len(valid) < min_names:
        return out
    spread_bps = 2 * half_spread / mid * 1e4
    if spec.liquidity < 1:
        order = np.lexsort((valid, spread_bps[valid]))
        valid = valid[order[: int(np.floor(len(valid) * spec.liquidity))]]
    if len(valid) < min_names:
        return out
    count = max(1, int(np.floor(len(valid) * 0.1)))
    slot = 0.5 / count
    if spec.kind == "original":
        ranked = valid[np.lexsort((valid, forecast_bps[valid]))]
        out[ranked[:count]] = -slot
        out[ranked[-count:]] = slot
    elif spec.kind == "adjusted":
        long_edge = forecast_bps[valid] - spread_bps[valid]
        short_edge = -forecast_bps[valid] - spread_bps[valid]
        objective = np.concatenate(
            [np.tile(long_edge, (count, 1)), np.tile(short_edge, (count, 1))]
        )
        side, selected = linear_sum_assignment(objective, maximize=True)
        out[valid[selected]] = np.where(side < count, slot, -slot)
    else:
        cost = spread_bps
        if spec.kind == "incremental":
            if current is None or expiring is None:
                raise ValueError("Incremental selection needs known current and expiry shares")
            proposed = np.sign(forecast_bps) * slot / hold / mid
            cost = incremental_cost_bps(proposed, expiring, current, mid, half_spread)
        multiple = 1.0 if spec.kind == "positive" else spec.threshold
        long = valid[forecast_bps[valid] > multiple * cost[valid]]
        short = valid[-forecast_bps[valid] > multiple * cost[valid]]
        if spec.kind == "positive":
            long = long[np.lexsort((long, -(forecast_bps[long] - cost[long])))]
            short = short[np.lexsort((short, -(-forecast_bps[short] - cost[short])))]
        else:
            long = long[np.lexsort((long, -forecast_bps[long]))]
            short = short[np.lexsort((short, forecast_bps[short]))]
        out[long[:count]] = slot
        out[short[:count]] = -slot
    return out


@dataclass
class Simulation:
    """Daily totals, aggregated execution audit and frozen new-sleeve decisions."""

    totals: dict[str, float]
    ledger: pl.DataFrame
    vintage: pl.DataFrame
    decision_weights: Array


def _validate_panels(
    mid: Array, half_spread: Array, forecasts_bps: Array, lag: int, hold: int, min_names: int
) -> None:
    if mid.shape != half_spread.shape or mid.shape != forecasts_bps.shape or mid.ndim != 2:
        raise ValueError("Price, half-spread and forecast panels must have equal (T,N) shape")
    if lag < 1 or hold < 1 or min_names < 2:
        raise ValueError("Need lag>=1, hold>=1 and min_names>=2")
    if not np.all(np.isfinite(mid) & (mid > 0)):
        raise ValueError("Every replay quote needs a finite positive midpoint")
    if not np.all(np.isfinite(half_spread) & (half_spread >= 0) & (half_spread < mid)):
        raise ValueError("Invalid quote half spread")


def simulate_day(
    mid: Array,
    half_spread: Array,
    forecasts_bps: Array,
    spec: StrategySpec,
    *,
    lag: int = 1,
    hold: int = 5,
    min_names: int = 10,
) -> Simulation:
    """Replay one session; choose at t, fill t+lag, expire t+lag+hold.

    Each new sleeve gets 1/hold of fixed reference capital. Share quantities are
    frozen at the decision mid, so no future fill price enters order sizing.
    """
    _validate_panels(mid, half_spread, forecasts_bps, lag, hold, min_names)
    t_count, n_names = mid.shape
    entries = np.zeros_like(mid)
    expiry = np.zeros_like(mid)
    new_weights = np.zeros_like(mid)
    q = np.zeros(n_names)
    cash = 1.0
    gross = np.zeros(t_count)
    costs = np.zeros(t_count)
    turnover = np.zeros(t_count)
    gross_exposure = np.zeros(t_count)
    net_exposure = np.zeros(t_count)
    hhi = np.zeros(t_count)
    orders = np.zeros(t_count, dtype=np.int64)
    opportunities = np.zeros(t_count, dtype=bool)
    for t in range(t_count):
        if t:
            gross[t] = float(q @ (mid[t] - mid[t - 1]))
        delta = entries[t] - expiry[t]
        delta = np.where(np.abs(delta) * mid[t] > 1e-12, delta, 0.0)
        costs[t] = float(np.abs(delta) @ half_spread[t])
        turnover[t] = float(np.abs(delta) @ mid[t])
        orders[t] = int(np.count_nonzero(delta))
        cash -= float(delta @ mid[t]) + costs[t]
        q += delta
        exposure = q * mid[t]
        gross_exposure[t] = np.abs(exposure).sum()
        net_exposure[t] = exposure.sum()
        if gross_exposure[t] > 1e-12:
            hhi[t] = float(np.sum((exposure / gross_exposure[t]) ** 2))
        if t + lag + hold >= t_count:
            continue
        opportunities[t] = int(np.isfinite(forecasts_bps[t]).sum()) >= min_names
        w = choose_weights(
            forecasts_bps[t],
            mid[t],
            half_spread[t],
            spec,
            current=q,
            expiring=expiry[t + lag],
            hold=hold,
            min_names=min_names,
        )
        new_weights[t] = w
        new_shares = w / hold / mid[t]
        entries[t + lag] += new_shares
        expiry[t + lag + hold] += new_shares
    if not np.allclose(q, 0, atol=1e-12, rtol=0):
        raise ValueError("Overnight inventory remained")
    if not np.isclose(cash - 1, gross.sum() - costs.sum(), atol=1e-10):
        raise ValueError("Self-financing cash ledger does not reconcile")
    totals = {
        "gross_bps_day": float(gross.sum() * 1e4),
        "spread_cost_bps_day": float(costs.sum() * 1e4),
        "net_bps_day": float((gross.sum() - costs.sum()) * 1e4),
        "turnover": float(turnover.sum()),
        "orders": float(orders.sum()),
        "decision_opportunities": float(opportunities.sum()),
        "active_decisions": float(np.count_nonzero(np.abs(new_weights).sum(axis=1) > 0)),
        "selected_stock_legs": float(np.count_nonzero(new_weights)),
        "mean_gross_exposure": float(gross_exposure.mean()),
        "mean_net_exposure": float(net_exposure.mean()),
        "mean_abs_net_exposure": float(np.abs(net_exposure).mean()),
        "max_gross_exposure": float(gross_exposure.max()),
        "mean_hhi_when_invested": float(hhi[gross_exposure > 1e-12].mean())
        if np.any(gross_exposure > 1e-12)
        else 0.0,
    }
    ledger = pl.DataFrame(
        {
            "bar_index": np.arange(t_count),
            "gross_pnl_bps": gross * 1e4,
            "spread_cost_bps": costs * 1e4,
            "net_pnl_bps": (gross - costs) * 1e4,
            "turnover": turnover,
            "orders": orders,
            "gross_exposure": gross_exposure,
            "net_exposure": net_exposure,
            "new_sleeve_gross": np.abs(new_weights).sum(axis=1),
        }
    )
    # Diagnostics are computed after all causal decisions, never fed back to selection.
    indices = np.flatnonzero(opportunities)
    enter, leave = indices + lag, indices + lag + hold
    w = new_weights[indices]
    returns = (mid[leave] - mid[enter]) / mid[enter]
    cost = (half_spread[enter] + half_spread[leave]) / mid[enter]
    vintage = pl.DataFrame(
        {
            "bar_index": indices,
            "gross_bps_5m": (w * returns).sum(axis=1) * 1e4,
            "spread_cost_bps_5m": (np.abs(w) * cost).sum(axis=1) * 1e4,
            "decision_cost_proxy_bps_5m": (np.abs(w) * 2 * half_spread[indices] / mid[indices]).sum(
                axis=1
            )
            * 1e4,
            "sleeve_gross": np.abs(w).sum(axis=1),
            "long_count": (w > 0).sum(axis=1),
            "short_count": (w < 0).sum(axis=1),
        }
    ).with_columns((pl.col("gross_bps_5m") - pl.col("spread_cost_bps_5m")).alias("net_bps_5m"))
    return Simulation(totals, ledger, vintage, new_weights)


def summarize(daily: pl.DataFrame, draws: int = 2000) -> pl.DataFrame:
    """Paired circular five-day-block intervals, including cross-rule simultaneous bands."""
    names = [s.name for s in strategies()]
    dates = daily["date"].unique().sort().to_list()
    segments = {"all": dates, "early64": dates[:-20], "validation20": dates[-20:]}
    records = []
    for segment, days in segments.items():
        if not days:
            continue
        data = daily.filter(pl.col("date").is_in(days))
        net = np.column_stack(
            [
                data.filter(pl.col("strategy") == s).sort("date")["net_bps_day"].to_numpy()
                for s in names
            ]
        )
        boot = bootstrap_indices(len(days), draws, 5, 42)
        sampled = net[boot].mean(axis=1)
        estimate = net.mean(axis=0)
        differences = sampled - sampled[:, [0]]
        observed = estimate - estimate[0]
        radius = float(
            np.quantile(np.max(np.abs(differences[:, 1:] - observed[None, 1:]), axis=1), 0.95)
        )
        for j, name in enumerate(names):
            part = data.filter(pl.col("strategy") == name)
            row: dict[str, Any] = {"segment": segment, "strategy": name, "days": len(days)}
            for col in [c for c in part.columns if c not in {"date", "strategy"}]:
                row[col] = float(part[col].to_numpy().mean())
            lo, hi = np.quantile(sampled[:, j], [0.025, 0.975])
            dlo, dhi = np.quantile(differences[:, j], [0.025, 0.975])
            row.update(
                net_ci_low=float(lo),
                net_ci_high=float(hi),
                improvement_vs_original=float(observed[j]),
                improvement_ci_low=float(dlo),
                improvement_ci_high=float(dhi),
                improvement_simultaneous_low=float(observed[j] - radius) if j else 0,
                improvement_simultaneous_high=float(observed[j] + radius) if j else 0,
                active_decision_share=float(
                    part["active_decisions"].to_numpy().sum()
                    / part["decision_opportunities"].to_numpy().sum()
                ),
                total_orders=int(part["orders"].sum()),
                total_active_decisions=int(part["active_decisions"].sum()),
                status="no_trades" if not part["orders"].sum() else "traded",
            )
            records.append(row)
    return pl.DataFrame(records)


def _load_inputs(
    predictions: Path, quote_dir: Path
) -> tuple[pl.DataFrame, pl.DataFrame, list[date], list[Path], list[str]]:
    """Validate model provenance and load the research's fixed H1 inputs."""
    pred = utc_frame(pl.read_parquet(predictions))
    for needed in ("y_hat_logret", "fold", "training_label_end_max"):
        if needed not in pred.columns:
            raise ValueError(f"Prediction provenance needs {needed}")
    if not pred["y_hat_logret"].is_finite().all():
        raise ValueError("Nonfinite forecast")
    if pred.filter(pl.col("training_label_end_max") >= pl.col("timestamp")).height:
        raise ValueError("Training label end must precede every prediction")
    pred = pred.with_columns((pl.col("y_hat_logret").exp() - 1).mul(1e4).alias("forecast_bps"))
    symbols = sorted(pred["instrument_id"].unique().to_list())
    files = [quote_dir / f"{s}.parquet" for s in symbols]
    quotes = utc_frame(pl.scan_parquet(files).select(*KEYS, "bid", "ask", "mid").collect())
    date_expr = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()
    dates = pred.select(date_expr.alias("date"))["date"].unique().sort().to_list()
    if len(dates) != 84:
        raise ValueError("This pre-specified H1 study expects 84 evaluation dates")
    return pred, quotes, dates, files, symbols


def run(predictions: Path, quote_dir: Path, out: Path) -> None:
    """Evaluate every rule on the same chronological quote and frozen forecast grid."""
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty result directory; preserve previous research")
    out.mkdir(parents=True, exist_ok=True)
    pred, quotes, dates, files, symbols = _load_inputs(predictions, quote_dir)
    date_expr = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()
    quote_days = quotes.with_columns(date_expr.alias("date")).partition_by("date", as_dict=True)
    pred_days = pred.with_columns(date_expr.alias("date")).partition_by("date", as_dict=True)
    daily_records, legacy_records, diagnostic_parts = [], [], []
    ledger_dir = out / "minute_ledger"
    ledger_dir.mkdir()
    for index, day in enumerate(dates):
        raw = quote_days[(day,)].sort("timestamp", "instrument_id")
        stamps = raw["timestamp"].unique().sort()
        if raw.height != len(stamps) * len(symbols):
            raise ValueError(f"Incomplete quote grid on {day}")
        if raw["instrument_id"].unique().sort().to_list() != symbols:
            raise ValueError("Quote universe changed")
        if not (stamps.diff().drop_nulls().dt.total_seconds() == 60).all():
            raise ValueError("Require true complete minute grid")
        aligned = raw.join(
            pred_days[(day,)].select(*KEYS, "forecast_bps"), on=KEYS, how="left"
        ).sort("timestamp", "instrument_id")
        shape = (len(stamps), len(symbols))
        mid = aligned["mid"].to_numpy().reshape(shape)
        bid = aligned["bid"].to_numpy().reshape(shape)
        ask = aligned["ask"].to_numpy().reshape(shape)
        if not np.allclose(mid, (bid + ask) / 2, atol=1e-8, rtol=0):
            raise ValueError("Stored midpoint disagrees with bid/ask")
        half = (ask - bid) / 2
        forecasts = aligned["forecast_bps"].to_numpy().reshape(shape)
        diagnostics = aligned.filter(pl.col("forecast_bps").is_not_null()).select(
            pl.lit(day).alias("date"),
            *KEYS,
            "forecast_bps",
            ((pl.col("ask") - pl.col("bid")) / pl.col("mid") * 1e4).alias("spread_bps"),
        )
        diagnostic_parts.append(diagnostics)
        ledgers = []
        for spec in strategies():
            result = simulate_day(mid, half, forecasts, spec)
            daily_records.append({"date": day, "strategy": spec.name, **result.totals})
            ledger = result.ledger.with_columns(
                pl.lit(day).alias("date"),
                pl.lit(spec.name).alias("strategy"),
                stamps.alias("timestamp"),
            )
            ledgers.append(ledger)
            legacy_records.append(
                {
                    "date": day,
                    "strategy": spec.name,
                    **{
                        c: result.vintage[c].mean()
                        for c in result.vintage.columns
                        if c != "bar_index"
                    },
                }
            )
        pl.concat(ledgers).write_parquet(ledger_dir / f"{day}.parquet")
        if index % 10 == 0 or index == len(dates) - 1:
            print(f"{day}: {index + 1}/{len(dates)} days; 13 strategies", flush=True)
    daily = pl.DataFrame(daily_records).sort("date", "strategy")
    daily.write_csv(out / "daily_portfolio.csv")
    summarize(daily).write_csv(out / "strategy_summary.csv")
    vintage = pl.DataFrame(legacy_records)
    vintage.write_csv(out / "daily_vintages.csv")
    vintage.group_by("strategy").agg(pl.exclude("date", "strategy").mean()).write_csv(
        out / "five_minute_summary.csv"
    )
    diagnostics = pl.concat(diagnostic_parts)
    diagnostics.write_parquet(out / "decision_forecast_spread.parquet")
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "strategies": [asdict(x) for x in strategies()],
        "predictions": str(predictions.resolve()),
        "prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "date_count": len(dates),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "validation_dates": [str(d) for d in dates[-20:]],
        "lag_minutes": 1,
        "hold_minutes": 5,
        "forecast_units": "expm1(predicted log return) times 10000, a point-prediction conversion",
        "pnl_units": "bps per day of fixed reference capital; exact fixed-share simple PnL",
        "costs": "Observed bid/ask on incremental net trades; no commission, impact or borrowing",
        "bootstrap": {"draws": 2000, "block_days": 5, "seed": 42},
        "source_files": [
            {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files
        ],
    }
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    """Run the offline comparison from real quotes and frozen OOS return forecasts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.predictions, args.quotes, args.out)


if __name__ == "__main__":
    main()
