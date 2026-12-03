"""Export the supplied V10 research artifacts into a portable replay bundle.

No fitting or WRDS requests occur here. Forecast mode preserves the notebook's
accepted research endpoints. Checkpoint mode prepares causal features with the
original frozen pipeline and checks all shared forecasts before export.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

from .data import normalize
from .engine import Config

QUOTE_FIELDS = ["timestamp", "ticker", "bid", "ask", "bid_size", "ask_size",
                "usable", "quote_age_s", "last_quote_timestamp"]
FORBIDDEN = {"actual_bps", "target_bps", "target_60s_bps", "target_valid",
             "accepted", "future_return_60s_bps"}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc(values):
    """V10 naive timestamps are New York wall time, never naive UTC."""
    ts = pd.to_datetime(values, errors="raise")
    if ts.isna().any():
        raise ValueError("Missing V10 timestamp")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("America/New_York", ambiguous="raise", nonexistent="raise")
    return ts.dt.tz_convert("UTC")


def discover_runs(results_root):
    """List complete GRU runs. Sorting is deterministic, never based on P&L."""
    rows = []
    for marker in sorted(Path(results_root).rglob("complete.json")):
        folder = marker.parent
        if folder.parent.name not in {"april_refit", "march_screen"}:
            continue
        record = _json(marker)
        if record.get("status") != "complete" or not (folder / "predictions.csv").is_file():
            continue
        cal_path = folder / ("frozen_march_calibration.json" if folder.parent.name == "april_refit"
                             else "march_calibration.json")
        cal = _json(cal_path) if cal_path.is_file() else {}
        rows.append({"run_dir": str(folder), "fold": folder.parent.name,
                     "configuration": record.get("experiment", {}).get("name", folder.name),
                     "seed": record.get("seed"), "calibration_alpha": cal.get("alpha"),
                     "prediction_rows": len(pd.read_csv(folder / "predictions.csv", usecols=["timestamp"])),
                     "checkpoint_available": (folder / "checkpoint.pt").is_file()})
    return pd.DataFrame(rows, columns=["run_dir", "fold", "configuration", "seed",
        "calibration_alpha", "prediction_rows", "checkpoint_available"])


def _verify_artifact(folder, record, name):
    path = folder / name
    expected = record.get("file_sha256", {}).get(name)
    if not expected or not path.is_file() or _sha(path) != expected:
        raise ValueError(f"Missing or modified {name}: it does not match complete.json in {folder}")


def _calibration(folder, root, fold, record):
    path = folder / ("frozen_march_calibration.json" if fold == "april_refit" else "march_calibration.json")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}; use calibrated=False only for an explicitly raw run")
    cal = _json(path)
    alpha = float(cal.get("alpha", float("nan")))
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("March calibration alpha must be finite and in [0,1]")
    if cal.get("fit_period") != "2024-03" or cal.get("metadata_verified") is not True:
        raise ValueError("Calibration must be the notebook's verified March-only calibration")
    if fold == "april_refit":
        plan = _json(root / "frozen_april_plan.json")
        key = f"{record['experiment']['name']}_seed{record['seed']}"
        if plan.get("calibrations", {}).get(key) != cal:
            raise ValueError("Calibration does not match the frozen April plan for this group/seed")
    return cal, path


def _paths(root, dates, day_paths):
    manifests = _json(root / "source_manifest.json")
    expected = {str(m["date"]): m for m in manifests}
    if len(expected) != len(manifests):
        raise ValueError("Duplicate source-manifest dates")
    supplied = None
    if day_paths is not None:
        entries = [Path(p) for p in day_paths]
        supplied = {p.stem: p for p in entries}
        if len(supplied) != len(entries):
            raise ValueError("Ambiguous daily feature paths")
    result = []
    for date in dates:
        if date not in expected:
            raise ValueError(f"No recorded V10 source manifest for {date}")
        info = expected[date]
        path = supplied.get(date) if supplied is not None else Path(info["feature_path"])
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Full 5-second feature cache missing for {date}: {path}. "
                "Use the Colab/Drive cache, not endpoint_features_val.parquet.")
        marker = _json(path.with_suffix(".manifest.json"))
        if marker.get("fingerprint") != info.get("fingerprint") or not info.get("fingerprint"):
            raise ValueError(f"Feature-cache fingerprint differs from this V10 run: {date}")
        if marker.get("row_count") != info.get("row_count"):
            raise ValueError(f"Feature-cache row-count metadata differs: {date}")
        result.append((path, info))
    return result


@contextmanager
def _frozen_modules(source_dir, protocol):
    """Import the user's saved pipeline after validating its recorded hashes.

    Only feature functions are called. Restore any existing notebook modules
    afterward so this export does not change the active training environment.
    """
    names = ["data_pipeline", "v9_pipeline", "v10_features", "v10_trades", "v10_pipeline"]
    source_dir = Path(source_dir).resolve()
    for name in names:
        path = source_dir / f"{name}.py"
        if not path.is_file() or _sha(path) != protocol.get("code_hashes", {}).get(name):
            raise ValueError(f"Saved feature source missing or hash mismatch: {path}")
    saved = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(source_dir))
    try:
        base = importlib.import_module("data_pipeline")
        pipeline = importlib.import_module("v10_pipeline")
        yield base, pipeline
    finally:
        sys.path.remove(str(source_dir))
        for name in names:
            sys.modules.pop(name, None)
            if saved[name] is not None:
                sys.modules[name] = saved[name]


def _features(paths, checkpoint, protocol, config, source_dir, symbols):
    cfg = dict(protocol)
    if config is not None:
        for field in ["grid_seconds", "horizon_seconds", "lookback_steps", "stride_steps",
                      "tick_size", "time_bin_minutes", "long_min_observations", "long_min_coverage",
                      "trade_enabled"]:
            if field in protocol and config.get(field) != protocol[field]:
                raise ValueError(f"Runtime CONFIG differs from saved V10 protocol: {field}")
        cfg.update(config)
    pp = checkpoint["preprocessor"]
    names = list(checkpoint["feature_columns"])
    outputs = []
    with _frozen_modules(source_dir, protocol) as (base, pipeline):
        if list(pipeline.feature_columns(cfg)) != list(checkpoint["all_feature_columns"]):
            raise ValueError("Saved pipeline's full feature order differs from checkpoint")
        for path, _ in paths:
            # Remove every target before any transformation. No endpoint label gate.
            raw = pd.read_parquet(path)
            raw = raw.drop(columns=[c for c in raw if c in FORBIDDEN or c.startswith("target_")])
            engineered = pipeline._impute(pipeline._derived(base._apply_preprocessor(raw, pp), cfg), pp)
            take = engineered.ticker.isin(symbols)
            part = engineered.loc[take, ["timestamp", "ticker"] + names].copy()
            part = part.rename(columns={"ticker": "symbol"})
            part["timestamp"] = _utc(part.timestamp)
            part[names] = part[names].astype("float32")
            outputs.append(part)
    return pd.concat(outputs, ignore_index=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def _parity(model, predictions, batch_size=128):
    windows, symbols, expected, errors = [], [], [], []
    count = 0

    def flush():
        nonlocal count
        if not windows:
            return
        actual = model.predictor.predict_windows(np.stack(windows), symbols, calibrated=False)
        reference = np.asarray(expected, dtype="float64")
        np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=1e-5,
            err_msg="V10 replay differs from saved notebook predictions; bundle was not exported")
        errors.append(float(np.max(np.abs(actual - reference))))
        count += len(reference)
        windows.clear(); symbols.clear(); expected.clear()

    for row in predictions.itertuples(index=False):
        window = model.window_at(row.symbol, row.timestamp)
        if window is None:
            raise ValueError(f"No complete causal window for saved endpoint {row.symbol} {row.timestamp}")
        windows.append(window); symbols.append(row.symbol); expected.append(row.raw_bps)
        if len(windows) >= batch_size:
            flush()
    flush()
    return {"passed": True, "checked_endpoints": count,
            "max_absolute_difference_bps": max(errors), "rtol": 2e-6, "atol_bps": 1e-5}


def export_v10_bundle(fit_dir, out_dir, *, dates=None, mode="forecasts", calibrated=True,
                      day_paths=None, config=None, source_dir=None):
    """Export one explicitly selected V10 GRU run; no retraining or model selection.

    dates=None chooses the first forecast date (forecast mode) or the first
    recorded fold session (checkpoint mode), independent of returns.
    Supply DAY_PATHS and CONFIG from the notebook when they are still in memory.
    A fresh runtime can use the saved source_manifest/protocol/source artifacts.
    The destination and its sibling ZIP must not already exist.
    """
    if mode not in {"forecasts", "checkpoint"}:
        raise ValueError("mode must be forecasts or checkpoint")
    folder, out = Path(fit_dir).resolve(), Path(out_dir).resolve()
    archive = out.with_name(out.name + ".zip")
    if out.exists() or archive.exists():
        raise FileExistsError(f"Choose a new out_dir; {out} or {archive} already exists")
    fold, root = folder.parent.name, folder.parent.parent
    if fold not in {"april_refit", "march_screen"}:
        raise ValueError("Select a complete GRU directory under april_refit or march_screen")
    record, protocol = _json(folder / "complete.json"), _json(root / "protocol.json")
    if record.get("status") != "complete":
        raise ValueError("Training run is incomplete")
    if protocol.get("version") != "l1_v10_sponsor_features_1":
        raise ValueError("This bridge expects the supplied V10 employer-features protocol")
    if protocol.get("grid_seconds") != 5 or protocol.get("horizon_seconds") != 60:
        raise ValueError("V10 replay requires the original 5-second grid / 60-second target")
    _verify_artifact(folder, record, "predictions.csv")
    pred = pd.read_csv(folder / "predictions.csv", usecols=["ticker", "timestamp", "predicted_bps"],
                       dtype={"ticker": str}).rename(columns={"ticker": "symbol", "predicted_bps": "raw_bps"})
    if pred.empty or pred.symbol.isna().any():
        raise ValueError("Saved V10 predictions are empty or have missing symbols")
    pred["timestamp"] = _utc(pred.timestamp)
    # Recover the notebook's float32 inference values before float64 calibration.
    pred["raw_bps"] = pd.to_numeric(pred.raw_bps, errors="raise").astype("float32").astype("float64")
    if not np.isfinite(pred.raw_bps).all() or pred.duplicated(["timestamp", "symbol"]).any():
        raise ValueError("Nonfinite or duplicate V10 forecasts")
    local_dates = pred.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    allowed_month = "2024-04" if fold == "april_refit" else "2024-03"
    if not local_dates.str.startswith(allowed_month).all():
        raise ValueError("Prediction dates do not match the saved development fold")
    if isinstance(dates, str):
        dates = [dates]
    all_pred = pred.copy()
    source_dates = {str(m["date"]) for m in _json(root / "source_manifest.json")
                    if str(m["date"]).startswith(allowed_month)}
    allowed_dates = source_dates if mode == "checkpoint" else set(local_dates)
    if not allowed_dates:
        raise ValueError("No recorded sessions for the selected development fold")
    requested = sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates}) if dates else [min(allowed_dates)]
    if not set(requested).issubset(allowed_dates):
        raise ValueError(f"Requested dates have no eligible saved artifacts: {sorted(set(requested)-allowed_dates)}")
    pred = pred.loc[local_dates.isin(requested)].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    parity_dates = requested if len(pred) else [local_dates.min()]
    parity_pred = pred if len(pred) else all_pred.loc[local_dates.isin(parity_dates)].reset_index(drop=True)
    # Only V10's original whole-minute endpoints; do not shift forecasts to make them fit.
    if not ((pred.timestamp.dt.second == 0) & (pred.timestamp.dt.microsecond == 0) &
            (pred.timestamp.dt.nanosecond == 0)).all():
        raise ValueError("V10 forecast endpoints must lie on whole-minute boundaries")
    calibration, calibration_path = (None, None)
    if calibrated:
        calibration, calibration_path = _calibration(folder, root, fold, record)
    alpha = float(calibration["alpha"]) if calibrated else 1.0
    paths = _paths(root, requested, day_paths)
    symbols = sorted(protocol["tickers"]) if mode == "checkpoint" else sorted(pred.symbol.unique().tolist())
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("V10 protocol ticker universe must be nonempty and unique")
    quote_parts, audits = [], []
    for path, info in paths:
        frame = pd.read_parquet(path, columns=QUOTE_FIELDS)
        if len(frame) != int(info["row_count"]):
            raise ValueError(f"Feature cache row count differs from its manifest: {path}")
        frame["timestamp"] = _utc(frame.timestamp)
        frame["last_quote_timestamp"] = _utc(frame.last_quote_timestamp.dropna()).reindex(frame.index)
        if not frame.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").eq(str(info["date"])).all():
            raise ValueError("Feature-cache timestamps do not match the recorded session")
        if frame.duplicated(["timestamp", "ticker"]).any():
            raise ValueError("Duplicate quote snapshots in V10 cache")
        if not frame.usable.dropna().isin([True, False, 0, 1]).all():
            raise ValueError("V10 usable flag must be boolean")
        sub = frame.loc[frame.ticker.isin(symbols)]
        usable = sub.usable.fillna(False).astype(bool)
        selected = sub.loc[usable].copy()
        age = pd.to_numeric(selected.quote_age_s, errors="raise")
        if (not np.isfinite(age).all() or not age.between(0, float(protocol["max_quote_age_seconds"])).all()
                or selected.last_quote_timestamp.isna().any()
                or (selected.last_quote_timestamp > selected.timestamp).any()):
            raise ValueError("A usable quote is stale, missing, or from the future")
        if ((selected.timestamp-selected.last_quote_timestamp).dt.total_seconds()-age).abs().gt(1e-6).any():
            raise ValueError("Quote age differs from original quote timestamp")
        if (selected.ask <= selected.bid).any() or (selected[["bid_size", "ask_size"]] <= 0).any().any():
            raise ValueError("V10 usable quote has invalid spread or size")
        normalized = normalize(selected.rename(columns={"ticker": "symbol"}), size_multiplier=1)
        quote_parts.append(normalized)
        audits.append({"date": str(info["date"]), "source": str(path), "source_sha256": _sha(path),
                       "source_rows": len(frame), "selected_symbol_rows": len(sub),
                       "usable_quote_rows": len(normalized), "unusable_rows_excluded": int((~usable).sum())})
    quotes = pd.concat(quote_parts, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    matched = pred.merge(quotes[["timestamp", "symbol"]], on=["timestamp", "symbol"], how="left", indicator=True)
    if not matched._merge.eq("both").all():
        raise ValueError("Some saved forecasts lack a matching usable quote; check cache provenance")
    forecasts = pred[["timestamp", "symbol"]].copy()
    forecasts["prediction_bps"] = pred.raw_bps.to_numpy() * alpha
    forecasts["available_at"] = forecasts.timestamp
    warnings = [
        "March and April are development periods in V10; this is not an untouched test or proof of profitability.",
        "Execution uses 5-second top-of-book snapshots, assumed fees/latency and displayed liquidity; actual fills are unknown.",
    ]
    if mode == "forecasts":
        warnings.append("Saved forecasts include only research endpoints with future-valid targets. This selection limits trading conclusions; the model is not running during replay.")
    else:
        warnings.append("The neural checkpoint runs during replay on precomputed causal features. Eligibility uses only past/current features, independently of future targets.")
    if calibrated and alpha == 0:
        warnings.append("Frozen March alpha is zero: calibrated forecasts are zero, so no signal-driven entries are expected.")
    if fold == "march_screen" and calibrated:
        warnings.append("March calibration was fitted on this same development period.")
    configuration, seed = record["experiment"]["name"], int(record["seed"])
    name = (f"V10 {configuration} / seed {seed} / {'March-calibrated' if calibrated else 'raw'} / "
            + ("checkpoint inference (precomputed features)" if mode == "checkpoint" else "saved forecasts"))
    manifest = {"schema_version": 1, "mode": mode, "source": "V10 development replay",
                "evaluation_role": "development", "model_name": name, "fold": fold,
                "configuration": configuration, "seed": seed, "calibrated": bool(calibrated),
                "calibration_alpha": alpha, "calibration_fit_period": "2024-03" if calibrated else None,
                "source_prediction_count": len(pred), "quote_count": len(quotes),
                "date_start": requested[0], "date_end": requested[-1], "dates": requested,
                "symbols": symbols, "size_unit": "shares", "size_multiplier": 1,
                "timestamp_timezone": "UTC", "source_timezone": "America/New_York",
                "horizon_seconds": 60, "grid_seconds": 5, "warnings": warnings,
                "source_run": str(folder), "source_predictions_sha256": _sha(folder / "predictions.csv"),
                "training_signature": record.get("training_signature"), "quote_audit": audits,
                "forecast_availability": "Logical endpoint availability; execution latency is configured separately.",
                "parity": {"checked": False, "reason": "Forecast mode copies saved inference outputs; no checkpoint inference."}}
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=out.name + ".partial-", dir=out.parent))
    try:
        quotes.to_csv(stage / "quotes.csv", index=False)
        forecasts.to_csv(stage / "forecasts.csv", index=False)
        _write_json(stage / "config.json", asdict(Config()))
        if calibrated:
            shutil.copy2(calibration_path, stage / "calibration.json")
        if mode == "checkpoint":
            _verify_artifact(folder, record, "checkpoint.pt")
            from .v10_model import V10CheckpointModel, V10Predictor
            predictor = V10Predictor(folder / "checkpoint.pt")
            features = _features(paths, predictor.checkpoint, protocol, config,
                                 source_dir or root / "source", symbols)
            features.to_parquet(stage / "features.parquet", index=False)
            shutil.copy2(folder / "checkpoint.pt", stage / "checkpoint.pt")
            model = V10CheckpointModel(stage / "checkpoint.pt", stage / "features.parquet",
                                      stage / "calibration.json" if calibrated else None)
            if len(pred):
                manifest["parity"] = _parity(model, parity_pred)
            else:
                reference_paths = _paths(root, parity_dates, day_paths)
                reference_features = _features(reference_paths, predictor.checkpoint, protocol, config,
                                               source_dir or root / "source", symbols)
                reference_path = stage / "parity_reference.parquet"
                reference_features.to_parquet(reference_path, index=False)
                reference_model = V10CheckpointModel(stage / "checkpoint.pt", reference_path)
                manifest["parity"] = _parity(reference_model, parity_pred)
                reference_path.unlink()
            manifest["parity"]["reference_dates"] = parity_dates
            manifest["parity"]["separate_reference_session"] = not bool(len(pred))
            manifest["feature_row_count"] = len(features)
            manifest["feature_columns"] = list(predictor.feature_columns)
        manifest["bundle_sha256"] = {p.name: _sha(p) for p in sorted(stage.iterdir()) if p.is_file()}
        _write_json(stage / "manifest.json", manifest)
        # Fail before publishing if the replay loader finds incompatible artifacts.
        from .bundle import load_bundle
        load_bundle(stage)
        stage.rename(out)
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for path in sorted(out.iterdir()):
                z.write(path, f"{out.name}/{path.name}")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"directory": str(out), "archive": str(archive), "manifest": manifest}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", dest="list_root", help="List completed V10 GRU runs under this folder")
    p.add_argument("--fit-dir")
    p.add_argument("--out")
    p.add_argument("--dates", nargs="+")
    p.add_argument("--mode", choices=["forecasts", "checkpoint"], default="forecasts")
    p.add_argument("--raw", action="store_true", help="Use raw forecasts instead of the frozen March scalar")
    args = p.parse_args()
    if args.list_root:
        print(discover_runs(args.list_root).to_string(index=False))
        return
    if not args.fit_dir or not args.out:
        p.error("Provide --fit-dir and --out, or --list")
    result = export_v10_bundle(args.fit_dir, args.out, dates=args.dates, mode=args.mode, calibrated=not args.raw)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
