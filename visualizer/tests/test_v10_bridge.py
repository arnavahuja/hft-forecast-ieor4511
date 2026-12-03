"""V10 integration tests use real temporary CSV/Parquet/JSON artifacts.

The fixture models the notebook's saved-file contract, not a trained model.
No user market data or fitted checkpoint is embedded in this test suite.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from hft.v10_bridge import discover_runs, export_v10_bundle


def _json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _update_prediction_receipt(fit: Path):
    receipt_path = fit / "complete.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["file_sha256"]["predictions.csv"] = _sha(fit / "predictions.csv")
    _json(receipt_path, receipt)


def _write_calibration(root: Path, fit: Path, alpha=0.5):
    cal = {
        "version": "v9-calibration-reporting-2026-11-20.1",
        "alpha": alpha,
        "method": "lower weighted median of y/p with weights abs(p), constrained to [0,1]",
        "fit_period": "2024-03",
        "metadata_verified": True,
        "n": 100,
        "n_nonzero_predictions": 100,
        "sample_keys_sha256": "b" * 64,
        "target_sha256": "c" * 64,
        "prediction_sha256": "d" * 64,
        "first_timestamp": "2024-03-01 09:40:00",
        "last_timestamp": "2024-03-28 15:58:00",
    }
    _json(fit / "frozen_march_calibration.json", cal)
    _json(root / "frozen_april_plan.json", {
        "version": "V10_all_prespecified_ablations",
        "experiments": [{"name": "short_control"}],
        "seeds": [42],
        "calibrations": {"short_control_seed42": cal},
        "april_is_independent_test": False,
    })
    return cal


@pytest.fixture
def v10_files(tmp_path):
    root = tmp_path / "results_l1_v10_employer_features" / "fixture_protocol" / "quotes_only"
    fit = root / "april_refit" / "short_control_seed42_123456abcdef"
    fit.mkdir(parents=True)
    cache = tmp_path / "feature_cache_l1_v8" / "fixture_code_hash"
    cache.mkdir(parents=True)
    protocol = {
        "version": "l1_v10_sponsor_features_1",
        "tickers": ["AAPL", "MSFT"],
        "start_date": "2024-01-03",
        "end_date": "2024-04-30",
        "grid_seconds": 5,
        "horizon_seconds": 60,
        "lookback_steps": 60,
        "stride_steps": 12,
        "max_quote_age_seconds": 10.0,
        "tick_size": 0.01,
        "time_bin_minutes": 30,
        "development_only": True,
        "may_or_june_loaded": False,
        "trade_enabled": False,
        "code_hashes": {"data_pipeline": "a" * 64},
        "folds": [
            {"name": "march_screen", "train_end": "2024-02-29", "val_start": "2024-03-01", "val_end": "2024-03-31"},
            {"name": "april_refit", "train_end": "2024-03-31", "val_start": "2024-04-01", "val_end": "2024-04-30"},
        ],
    }
    _json(root / "protocol.json", protocol)
    _json(root / "trade_data_status.json", {"complete": False, "status": "unavailable"})
    manifests, paths = [], []
    for day in ("2024-04-01", "2024-04-02"):
        timestamps = pd.date_range(day + " 09:30:05", periods=180, freq="5s")
        parts = []
        for symbol in protocol["tickers"]:
            part = pd.DataFrame({
                "timestamp": timestamps,
                "ticker": symbol,
                "session_date": pd.Timestamp(day),
                "bid": 100.0,
                "ask": 100.02,
                "bid_size": 200.0,
                "ask_size": 400.0,
                "usable": True,
                "quote_age_s": 0.0,
                "last_quote_timestamp": timestamps,
                "target_valid": True,
                "target_60s_bps": 999999.0,
            })
            # The training cache retains missing/stale grid rows with NaN quotes.
            part.loc[11, ["bid", "ask", "bid_size", "ask_size"]] = np.nan
            part.loc[11, "usable"] = False
            part.loc[11, "quote_age_s"] = 15.0
            part.loc[11, "last_quote_timestamp"] -= pd.Timedelta(seconds=15)
            parts.append(part)
        frame = pd.concat(parts, ignore_index=True)
        path = cache / f"{day}.parquet"
        frame.to_parquet(path, index=False)
        policy = {key: protocol[key] for key in (
            "tickers", "grid_seconds", "horizon_seconds", "max_quote_age_seconds", "tick_size", "time_bin_minutes"
        )}
        policy.update(feature_code_version="a" * 64, implementation="v8.1.1")
        manifest = {
            "date": day,
            "feature_path": str(path),
            "source_path": str(tmp_path / "sampled_nbbo_cache" / day / "fixture_root_suffix_v2.parquet"),
            "source_sha256": "e" * 64,
            "fingerprint": hashlib.sha256(day.encode()).hexdigest(),
            "row_count": len(frame),
            "tickers": protocol["tickers"],
            "policy": policy,
        }
        _json(path.with_suffix(".manifest.json"), manifest)
        manifests.append(manifest)
        paths.append(path)
    _json(root / "source_manifest.json", manifests)
    prediction_table = pd.DataFrame({
        "ticker": ["AAPL", "AAPL"],
        "session_date": ["2024-04-01", "2024-04-02"],
        "timestamp": ["2024-04-01 09:40:00", "2024-04-02 09:40:00"],
        "actual_bps": [-50000.0, 50000.0],
        "predicted_bps": [12.5, -7.25],
    })
    prediction_table.to_csv(fit / "predictions.csv", index=False)
    _json(fit / "complete.json", {
        "status": "complete",
        "training_signature": "123456abcdef" + "f" * 52,
        "experiment": {"name": "short_control", "stock_aware": True, "head_type": "pressure"},
        "seed": 42,
        "file_sha256": {"predictions.csv": _sha(fit / "predictions.csv"), "checkpoint.pt": "0" * 64},
    })
    calibration = _write_calibration(root, fit)
    return {"root": root, "fit": fit, "cache": cache, "paths": paths, "calibration": calibration, "tmp": tmp_path}


def _export(v10_files, name="export", **kwargs):
    return export_v10_bundle(v10_files["fit"], v10_files["tmp"] / name, **kwargs)


def _read_export(result):
    root = Path(result["directory"])
    return root, pd.read_csv(root / "quotes.csv"), pd.read_csv(root / "forecasts.csv")


def test_forecast_export_localizes_new_york_preserves_shares_and_five_second_tape(v10_files):
    result = _export(v10_files)
    root, quotes, forecasts = _read_export(result)
    assert set(quotes) == {"timestamp", "symbol", "bid", "ask", "bid_size", "ask_size"}
    assert set(forecasts) == {"timestamp", "symbol", "prediction_bps", "available_at"}
    assert len(quotes) == 179  # AAPL, earliest day, minus one explicitly unusable row.
    assert len(forecasts) == 1
    assert quotes.symbol.unique().tolist() == ["AAPL"]
    assert quotes.bid_size.eq(200).all() and quotes.ask_size.eq(400).all()
    assert pd.Timestamp(forecasts.timestamp.iloc[0]) == pd.Timestamp("2024-04-01 13:40:00Z")
    assert pd.Timestamp(forecasts.available_at.iloc[0]) == pd.Timestamp(forecasts.timestamp.iloc[0])
    assert forecasts.prediction_bps.iloc[0] == pytest.approx(6.25)
    quote_times = pd.to_datetime(quotes.timestamp, utc=True)
    assert quote_times.iloc[0] == pd.Timestamp("2024-04-01 13:30:05Z")
    assert (quote_times.diff().dropna().dt.total_seconds() == 5).sum() > 170
    assert result["manifest"]["evaluation_role"] == "development"
    assert result["manifest"]["size_unit"] == "shares"
    assert result["manifest"]["warnings"]
    cfg = json.loads((root / "config.json").read_text())
    assert cfg["horizon_s"] == 60 and cfg["decision_s"] == 60 and cfg["decision_phase_s"] == 0
    assert Path(result["archive"]).is_file()
    with zipfile.ZipFile(result["archive"]) as archive:
        names = {Path(name).name for name in archive.namelist()}
    assert {"quotes.csv", "forecasts.csv", "config.json", "manifest.json"} <= names


def test_requested_date_and_raw_variant_use_the_actual_saved_forecasts(v10_files):
    _, quotes, forecasts = _read_export(_export(v10_files, dates=["2024-04-02"], calibrated=False))
    assert pd.to_datetime(quotes.timestamp, utc=True).dt.date.unique().tolist() == [pd.Timestamp("2024-04-02").date()]
    assert forecasts.prediction_bps.tolist() == [-7.25]


def test_all_requested_days_export_in_chronological_order(v10_files):
    _, quotes, forecasts = _read_export(_export(v10_files, dates=["2024-04-02", "2024-04-01"]))
    assert len(quotes) == 358
    assert forecasts.prediction_bps.tolist() == [6.25, -3.625]
    assert pd.to_datetime(quotes.timestamp, utc=True).is_monotonic_increasing


def test_zero_alpha_is_valid_and_does_not_invent_a_signal(v10_files):
    _write_calibration(v10_files["root"], v10_files["fit"], alpha=0.0)
    result = _export(v10_files)
    _, _, forecasts = _read_export(result)
    assert forecasts.prediction_bps.eq(0.0).all()
    from hft.bundle import load_bundle
    from hft.engine import Engine
    bundle = load_bundle(result["directory"])
    engine = Engine(bundle.model, bundle.config)
    list(engine.replay(bundle.quotes))
    assert not engine.fills
    assert engine.summary()["net_pnl"] == 0


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_frozen_alpha_is_rejected(v10_files, alpha):
    _write_calibration(v10_files["root"], v10_files["fit"], alpha)
    with pytest.raises((ValueError, AssertionError)):
        _export(v10_files)


def test_calibrated_mode_requires_its_frozen_calibration(v10_files):
    (v10_files["fit"] / "frozen_march_calibration.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        _export(v10_files)
    # Raw mode is explicit and can use saved forecasts without a calibration file.
    _, _, forecasts = _read_export(_export(v10_files, name="raw", calibrated=False))
    assert forecasts.prediction_bps.iloc[0] == 12.5


def test_changed_prediction_bytes_fail_the_training_receipt(v10_files):
    path = v10_files["fit"] / "predictions.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "predicted_bps"] = 9999.0
    frame.to_csv(path, index=False)
    with pytest.raises((ValueError, AssertionError)):
        _export(v10_files)


def test_prediction_duplicates_are_rejected_even_with_matching_receipt(v10_files):
    path = v10_files["fit"] / "predictions.csv"
    frame = pd.read_csv(path)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(path, index=False)
    _update_prediction_receipt(v10_files["fit"])
    with pytest.raises((ValueError, AssertionError)):
        _export(v10_files)


def test_future_labels_never_change_exported_forecasts_or_quotes(v10_files):
    _, quotes_a, forecasts_a = _read_export(_export(v10_files, name="before"))
    path = v10_files["fit"] / "predictions.csv"
    predictions = pd.read_csv(path)
    predictions["actual_bps"] *= -999
    predictions.to_csv(path, index=False)
    _update_prediction_receipt(v10_files["fit"])
    for path in v10_files["paths"]:
        frame = pd.read_parquet(path)
        frame["target_60s_bps"] = -999999999.0
        frame["target_valid"] = False
        frame.to_parquet(path, index=False)
    _, quotes_b, forecasts_b = _read_export(_export(v10_files, name="after"))
    pd.testing.assert_frame_equal(quotes_a, quotes_b)
    pd.testing.assert_frame_equal(forecasts_a, forecasts_b)


def test_missing_selected_day_does_not_fall_back_to_synthetic(v10_files):
    with pytest.raises((ValueError, FileNotFoundError)):
        _export(v10_files, dates=["2024-07-08"])


def test_forecasts_do_not_require_checkpoint_weights(v10_files):
    assert not (v10_files["fit"] / "checkpoint.pt").exists()
    result = _export(v10_files)
    assert Path(result["directory"]).is_dir()
    assert not (Path(result["directory"]) / "checkpoint.pt").exists()


def test_existing_destination_is_not_overwritten(v10_files):
    destination = v10_files["tmp"] / "export"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("prior run", encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        _export(v10_files)
    assert sentinel.read_text() == "prior run"


def test_run_discovery_reports_saved_artifacts_without_inventing_weights(v10_files):
    runs = discover_runs(v10_files["root"])
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["configuration"] == "short_control"
    assert row["seed"] == 42
    assert row["fold"] == "april_refit"
    assert row["prediction_rows"] == 2
    assert row["calibration_alpha"] == 0.5
    assert not bool(row["checkpoint_available"])
    assert Path(row["run_dir"]) == v10_files["fit"]


def test_mismatched_frozen_plan_is_rejected(v10_files):
    path = v10_files["root"] / "frozen_april_plan.json"
    plan = json.loads(path.read_text())
    plan["calibrations"]["short_control_seed42"]["alpha"] = 0.2
    _json(path, plan)
    with pytest.raises((ValueError, AssertionError)):
        _export(v10_files)


def test_forecast_must_have_a_current_executable_quote(v10_files):
    path = v10_files["paths"][0]
    frame = pd.read_parquet(path)
    at_prediction = frame.ticker.eq("AAPL") & frame.timestamp.eq(pd.Timestamp("2024-04-01 09:40:00"))
    frame.loc[at_prediction, "usable"] = False
    frame.loc[at_prediction, ["bid", "ask", "bid_size", "ask_size"]] = np.nan
    frame.to_parquet(path, index=False)
    with pytest.raises((ValueError, AssertionError)):
        _export(v10_files)


@pytest.mark.parametrize("problem", ["crossed", "future", "stale"])
def test_cache_rows_marked_usable_must_pass_price_and_asof_checks(v10_files, problem):
    path = v10_files["paths"][0]
    frame = pd.read_parquet(path)
    row = frame.index[frame.ticker.eq("AAPL")][2]
    assert bool(frame.loc[row, "usable"])
    if problem == "crossed":
        frame.loc[row, "bid"] = frame.loc[row, "ask"] + 1
    elif problem == "future":
        frame.loc[row, "last_quote_timestamp"] = frame.loc[row, "timestamp"] + pd.Timedelta(seconds=1)
        frame.loc[row, "quote_age_s"] = -1.0
    else:
        frame.loc[row, "last_quote_timestamp"] = frame.loc[row, "timestamp"] - pd.Timedelta(seconds=11)
        frame.loc[row, "quote_age_s"] = 11.0
    frame.to_parquet(path, index=False)
    with pytest.raises((ValueError, AssertionError)):
        _export(v10_files)
