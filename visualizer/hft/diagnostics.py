"""Explain saved-forecast replay decisions without changing the source bundle.

The optional raw comparison divides the exported forecasts by their verified
positive March alpha. It does not rerun a checkpoint or recover unavailable
pre-export values exactly.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .bundle import bundle_info, load_bundle
from .engine import Engine

FORECAST_COLUMNS = [
    "type", "symbol", "timestamp", "prediction_bps", "roundtrip_cost_bps",
    "action", "inference_ms",
]
ORDER_COLUMNS = ["type", "id", "symbol", "qty", "timestamp", "reason", "status"]
FILL_COLUMNS = [
    "type", "id", "symbol", "timestamp", "qty", "price", "mid", "fee",
    "latency_ms", "requested_qty", "unfilled_qty", "reason", "status",
]
EQUITY_COLUMNS = [
    "timestamp", "equity", "net_pnl", "gross_pnl", "fees",
    "realized_pnl_before_fees", "unrealized_pnl", "drawdown", "turnover",
    "positions", "gross_exposure", "fills", "orders", "pending",
]


class _DerivedRawTape:
    """Scale a validated tape in memory; leave the supplied model untouched."""

    name = "Derived raw diagnostic / exported forecast divided by frozen alpha"

    def __init__(self, supplied, alpha):
        self.supplied = supplied
        self.alpha = alpha

    def predict(self, symbol, history):
        value = self.supplied.predict(symbol, history)
        return None if value is None else value / self.alpha


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _quantiles(series):
    values = np.asarray(series, dtype=float)
    if not len(values):
        return {}
    names = ["min", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
    q = np.quantile(values, [0, .25, .5, .75, .9, .95, .99, 1])
    return dict(zip(names, map(float, q)))


def _records_csv(records, columns, path):
    frame = pd.DataFrame(records, columns=columns)
    if "positions" in frame:
        frame["positions"] = frame.positions.map(lambda value: json.dumps(value, sort_keys=True))
    frame.to_csv(path, index=False)


def _diagnostic_rows(bundle, forecasts, scenario, values):
    config = bundle.config
    rows = forecasts.rename(columns={"prediction_bps": "exported_prediction_bps"}).merge(
        bundle.quotes, on=["timestamp", "symbol"], how="left", validate="one_to_one"
    )
    rows.insert(0, "scenario", scenario)
    rows["prediction_bps"] = values
    rows["absolute_forecast_bps"] = rows.prediction_bps.abs()
    midpoint = (rows.bid + rows.ask) / 2
    rows["spread_bps"] = (rows.ask - rows.bid) / midpoint * 10_000
    rows["roundtrip_fee_bps"] = 2 * config.fee_per_share / midpoint * 10_000
    rows["roundtrip_slippage_bps"] = 2 * config.slippage_bps
    rows["roundtrip_cost_bps"] = (
        rows.spread_bps + rows.roundtrip_fee_bps + rows.roundtrip_slippage_bps
    )
    rows["entry_hurdle_bps"] = rows.roundtrip_cost_bps + config.threshold_bps
    rows["margin_over_hurdle_bps"] = rows.absolute_forecast_bps - rows.entry_hurdle_bps
    rows["direction_allowed"] = (rows.prediction_bps > 0) | (
        (rows.prediction_bps < 0) & config.allow_short
    )
    rows["passes_signal_gate"] = (
        (rows.absolute_forecast_bps > rows.entry_hurdle_bps) & rows.direction_allowed
    )

    local = rows.timestamp.dt.tz_convert("America/New_York")
    rows["session_date"] = local.dt.strftime("%Y-%m-%d")
    rows["hour_et"] = local.dt.strftime("%Y-%m-%d %H:00:00%z")
    quote_dates = bundle.quotes.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    ends = bundle.quotes.groupby(quote_dates).timestamp.max()
    until_end = (rows.session_date.map(ends) - rows.timestamp).dt.total_seconds()
    seconds = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second
    rows["closing_buffer"] = (
        (seconds >= 16 * 3600 - config.close_buffer_s)
        | (until_end <= max(config.close_buffer_s, config.horizon_s + 30))
    )
    rows["passes_gate_outside_closing_buffer"] = rows.passes_signal_gate & ~rows.closing_buffer
    return rows


def _run_scenario(bundle, forecasts, scenario, model, values, output):
    rows = _diagnostic_rows(bundle, forecasts, scenario, values)
    engine = Engine(model, bundle.config)
    for _ in engine.replay(bundle.quotes):
        pass

    decisions = {
        (pd.Timestamp(row["timestamp"]), row["symbol"]): row["action"]
        for row in engine.predictions
    }
    entries = {
        (pd.Timestamp(row["timestamp"]), row["symbol"])
        for row in engine.orders
        if row["type"] == "order" and row["reason"] == "entry"
    }
    keys = list(zip(rows.timestamp, rows.symbol))
    rows["engine_decision_recorded"] = [key in decisions for key in keys]
    rows["engine_action"] = [decisions.get(key, "") for key in keys]
    rows["entry_order_submitted"] = [key in entries for key in keys]
    rows["decision_skip_reason"] = np.where(
        rows.engine_decision_recorded, "",
        np.where(rows.closing_buffer, "closing_buffer", "engine_state_no_prediction_event"),
    )

    output.mkdir()
    for name, columns in [
        ("orders", ORDER_COLUMNS), ("fills", FILL_COLUMNS),
        ("predictions", FORECAST_COLUMNS), ("equity", EQUITY_COLUMNS),
    ]:
        _records_csv(getattr(engine, name), columns, output / f"{name}.csv")
    engine_summary = engine.summary()
    _write_json(output / "summary.json", {
        "scenario": scenario, "model": model.name, "config": asdict(bundle.config),
        **engine_summary,
    })

    summary = {
        "scenario": scenario,
        "model": model.name,
        "saved_forecasts": len(rows),
        "nonzero_forecasts": int(rows.prediction_bps.ne(0).sum()),
        "signal_gate_passes": int(rows.passes_signal_gate.sum()),
        "signal_gate_passes_outside_closing_buffer": int(rows.passes_gate_outside_closing_buffer.sum()),
        "forecasts_skipped_closing_buffer": int((~rows.engine_decision_recorded & rows.closing_buffer).sum()),
        "forecasts_without_engine_decision": int((~rows.engine_decision_recorded).sum()),
        "forecasts_skipped_other_engine_state": int((~rows.engine_decision_recorded & ~rows.closing_buffer).sum()),
        "engine_decisions": len(engine.predictions),
        "engine_entry_orders": len(entries),
        "engine_orders": engine.next_id,
        "engine_fills": len(engine.fills),
        "absolute_forecast_quantiles_bps": _quantiles(rows.absolute_forecast_bps),
        "entry_hurdle_quantiles_bps": _quantiles(rows.entry_hurdle_bps),
        "margin_over_hurdle_quantiles_bps": _quantiles(rows.margin_over_hurdle_bps),
        "engine_summary": engine_summary,
        "output_directory": scenario,
    }
    return rows, summary


def _group_summary(rows, group_columns):
    result = rows.groupby(["scenario"] + group_columns, sort=True, dropna=False).agg(
        saved_forecasts=("prediction_bps", "size"),
        nonzero_forecasts=("prediction_bps", lambda values: int(values.ne(0).sum())),
        signal_gate_passes=("passes_signal_gate", "sum"),
        gate_passes_outside_closing_buffer=("passes_gate_outside_closing_buffer", "sum"),
        closing_buffer_forecasts=("closing_buffer", "sum"),
        engine_decisions=("engine_decision_recorded", "sum"),
        entry_orders_submitted=("entry_order_submitted", "sum"),
        mean_absolute_forecast_bps=("absolute_forecast_bps", "mean"),
        max_absolute_forecast_bps=("absolute_forecast_bps", "max"),
        median_entry_hurdle_bps=("entry_hurdle_bps", "median"),
        maximum_margin_over_hurdle_bps=("margin_over_hurdle_bps", "max"),
    ).reset_index()
    return result


def diagnose_bundle(bundle_dir, out_dir, *, compare_raw=False):
    """Validate and replay a forecast bundle, writing a separate diagnostic run.

    The source is never modified. Outputs describe the entire exported period,
    using the saved config rather than any transient dashboard control changes.
    An existing nonempty output directory is rejected.
    """
    source, destination = Path(bundle_dir).resolve(), Path(out_dir).resolve()
    if destination == source or source in destination.parents:
        raise ValueError("Diagnostic output must be outside the source bundle")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Output directory is not empty: {destination}")

    manifest, _ = bundle_info(source)
    if manifest.get("mode", "forecasts") != "forecasts":
        raise ValueError("Diagnostics currently support saved-forecast bundles only")
    bundle = load_bundle(source)
    verified_alpha = bundle.manifest.get("calibration_alpha")
    if bundle.manifest.get("calibrated", False) and "calibration_alpha" not in bundle.manifest:
        # Older valid bundles may record alpha only in calibration.json.
        # Both bundle_info and load_bundle have validated this calibration.
        calibration = json.loads((source / "calibration.json").read_text(encoding="utf-8"))
        verified_alpha = float(calibration["alpha"])
    forecasts = pd.read_csv(source / "forecasts.csv")
    for column in ("timestamp", "available_at"):
        forecasts[column] = pd.to_datetime(forecasts[column], utc=True)
    forecasts = forecasts.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    supplied_values = forecasts.prediction_bps.to_numpy(dtype=float)

    source_hashes = {
        path.name: _hash(path)
        for path in sorted(source.iterdir())
        if path.is_file() and path.name in {
            "manifest.json", "quotes.csv", "forecasts.csv", "config.json", "calibration.json"
        }
    }
    comparison = {"requested": bool(compare_raw), "status": "not_requested"}
    raw_values, raw_model = None, None
    if compare_raw:
        if not bundle.manifest.get("calibrated", False):
            comparison.update(status="skipped_already_raw",
                              reason="The supplied bundle is already marked raw; no duplicate replay was run.")
        else:
            alpha = float(verified_alpha)
            if alpha == 0:
                comparison.update(status="unavailable",
                                  reason="Frozen alpha is zero. Raw forecasts cannot be reconstructed from zero-scaled exports.")
            else:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    raw_values = supplied_values / alpha
                if not np.isfinite(raw_values).all():
                    raise ValueError("Dividing exported forecasts by alpha produced nonfinite raw estimates")
                raw_model = _DerivedRawTape(bundle.model, alpha)
                comparison.update(
                    status="derived_in_memory", alpha=alpha,
                    reason="Exported forecasts divided by verified positive frozen alpha; no checkpoint rerun.",
                    limitation="This is a diagnostic reconstruction, not a verified exact match to unavailable source raw predictions.",
                )

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    try:
        rows, supplied = _run_scenario(
            bundle, forecasts, "supplied", bundle.model, supplied_values, stage / "supplied"
        )
        frames = [rows]
        scenarios = {"supplied": supplied}
        if raw_values is not None:
            raw_rows, raw_summary = _run_scenario(
                bundle, forecasts, "derived_raw", raw_model, raw_values, stage / "derived_raw"
            )
            frames.append(raw_rows)
            scenarios["derived_raw"] = raw_summary
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(stage / "signal_diagnostics.csv", index=False)
        _group_summary(combined, ["symbol"]).to_csv(stage / "by_symbol.csv", index=False)
        _group_summary(combined, ["session_date", "hour_et"]).to_csv(stage / "by_hour.csv", index=False)

        summary = {
            "schema_version": 1,
            "analysis": "Saved-forecast signal gates and actual execution replay",
            "source": {
                "bundle_directory": str(source),
                "model_name": bundle.manifest.get("model_name"),
                "evaluation_role": bundle.manifest.get("evaluation_role"),
                "fold": bundle.manifest.get("fold"),
                "configuration": bundle.manifest.get("configuration"),
                "seed": bundle.manifest.get("seed"),
                "calibrated": bundle.manifest.get("calibrated", False),
                "calibration_alpha": verified_alpha,
                "dates": bundle.manifest.get("dates"),
                "quote_count": len(bundle.quotes),
                "forecast_count": len(forecasts),
                "file_sha256": source_hashes,
                "warnings": bundle.manifest.get("warnings", []),
            },
            "config": asdict(bundle.config),
            "scope": "Whole exported period; saved bundle settings, not transient dashboard control changes.",
            "definitions": {
                "roundtrip_cost_bps": "spread/mid*10000 + 2*fee_per_share/mid*10000 + 2*slippage_bps",
                "entry_hurdle_bps": "roundtrip_cost_bps + threshold_bps",
                "signal_gate": "abs(prediction) strictly exceeds its own row's hurdle and its direction is allowed",
                "signal_gate_is_not_a_fill": "Inventory, pending orders, exits, closing buffers, latency and liquidity still apply.",
                "engine_state_no_prediction_event": "A saved forecast exists but the engine emitted no prediction event outside closing time; inspect order/position lifecycle.",
            },
            "raw_comparison": comparison,
            "scenarios": scenarios,
        }
        _write_json(stage / "summary.json", summary)
        if destination.exists():
            if any(destination.iterdir()):
                raise FileExistsError(f"Output directory became nonempty: {destination}")
            destination.rmdir()
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare-raw", action="store_true")
    args = parser.parse_args()
    summary = diagnose_bundle(args.bundle, args.out, compare_raw=args.compare_raw)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

