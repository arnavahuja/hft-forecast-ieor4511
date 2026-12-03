"""End-to-end export using the actual attached V10 feature implementation.

Set V10_NOTEBOOK to the supplied notebook to enable these tests. All prices,
weights, metadata and calibration values below are synthetic test fixtures.
No model is trained, notebook cell is run, or external account is accessed.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from hft.bundle import load_bundle
from hft.engine import Engine
from hft.v10_bridge import export_v10_bundle


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str))


@pytest.fixture(scope="module")
def native_modules(tmp_path_factory):
    path = os.environ.get("V10_NOTEBOOK")
    if not path:
        pytest.skip("Set V10_NOTEBOOK for actual-source feature-pipeline integration")
    notebook = json.loads(Path(path).read_text())
    wanted = ["data_pipeline", "v9_pipeline", "v10_features", "v10_trades", "v10_pipeline", "v9_training"]
    source = tmp_path_factory.mktemp("v10_actual_source")
    for cell in notebook["cells"]:
        text = "".join(cell.get("source", []))
        if text.startswith("%%writefile"):
            header, body = text.split("\n", 1)
            name = Path(header.split()[-1]).stem
            if name in wanted:
                (source / f"{name}.py").write_text(body)
    assert all((source / f"{name}.py").is_file() for name in wanted)
    saved = {name: sys.modules.pop(name, None) for name in wanted}
    sys.path.insert(0, str(source))
    try:
        modules = {name: importlib.import_module(name) for name in wanted}
        yield source, modules
    finally:
        sys.path.remove(str(source))
        for name in wanted:
            sys.modules.pop(name, None)
            if saved[name] is not None:
                sys.modules[name] = saved[name]


@pytest.fixture(params=["short_control", "long_flow"])
def native_run(tmp_path, native_modules, request):
    source, modules = native_modules
    base, dp, lf, tr = (modules[n] for n in ["data_pipeline", "v10_pipeline", "v10_features", "v9_training"])
    root = tmp_path / "research" / "quotes_only"
    fit = root / "april_refit" / f"{request.param}_seed42_synthetic"
    fit.mkdir(parents=True)
    saved_source = root / "source"
    shutil.copytree(source, saved_source)
    raw_dir, cache_dir = tmp_path / "raw", tmp_path / "features"
    config = dict(tickers=["AAPL", "MSFT"], start_date="2024-01-03", end_date="2024-04-30",
                  grid_seconds=5, horizon_seconds=60, lookback_steps=60, stride_steps=12,
                  max_quote_age_seconds=10., tick_size=.01, time_bin_minutes=30,
                  long_min_observations=12, long_min_coverage=.75, trade_enabled=False,
                  raw_cache_dir=str(raw_dir), feature_cache_dir=str(cache_dir),
                  feature_code_version=_sha(source / "data_pipeline.py"),
                  local_work_dir=str(tmp_path / "matrices"), output_dir=str(root))
    protocol = {**config, "version": "l1_v10_sponsor_features_1",
                "code_hashes": {p.stem: _sha(p) for p in saved_source.glob("*.py")}}
    schedule = []
    for date in ["2024-01-03", "2024-04-02"]:
        opening, closing = pd.Timestamp(f"{date} 09:30:00"), pd.Timestamp(f"{date} 09:50:00")
        times = pd.date_range(opening, closing, freq="5s")
        rows = []
        for index, ticker in enumerate(config["tickers"]):
            for k, ts in enumerate(times):
                bid = round(100 + index * 10 + .01 * (k % 31) + .03 * np.sin(k / 7), 2)
                ask = round(bid + .02 + .01 * (k % 3 == 0), 2)
                if date == "2024-04-02" and ticker == "AAPL" and ts.time().isoformat() == "09:42:00":
                    ask = bid - .01  # a future bad quote invalidates the label at09:41, not its past.
                rows.append(dict(date=date, time_m=ts.strftime("%H:%M:%S"), sym_root=ticker,
                                 taq_root=ticker, taq_suffix="", best_bid=bid, best_ask=ask,
                                 best_bidsizeshares=300 + (k % 11) * 20,
                                 best_asksizeshares=350 + (k % 7) * 25, n_quote_updates=1 + k % 3))
        directory = raw_dir / date
        directory.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(directory / "test_root_suffix_v2.parquet", index=False)
        schedule.append(dict(date=pd.Timestamp(date),
                             market_open=opening.tz_localize("America/New_York").tz_convert("UTC"),
                             market_close=closing.tz_localize("America/New_York").tz_convert("UTC")))
    schedule = pd.DataFrame(schedule).set_index("date")
    built = base.build_feature_cache(config, schedule)
    paths = built["day_paths"]
    pp = dp.fit_preprocessor(paths, "2024-03-31", config)
    fold = dict(name="april_refit", train_end="2024-03-31", val_start="2024-04-01", val_end="2024-04-30")
    bundle = dp.materialize_fold(paths, pp, fold, config)
    pressure = ["spread_bps", "imbalance", "microprice_dev_bps", "imbalance_change",
                "microprice_change_bps", "bid_size_stock_z", "ask_size_stock_z", "sampled_ofi_norm"]
    audit_only = {"vol_observed_5m_bps", "long_transition_coverage_5m", "long_history_fraction_5m", "ret_5m_available"}
    extra = [] if request.param == "short_control" else [f for f in lf.LONG_FEATURES34 if f not in audit_only]
    endpoint = pressure + extra
    features = list(dict.fromkeys(base.BASE_FEATURES28 + endpoint))
    experiment = dict(name=request.param, features=features, encoder_features=base.BASE_FEATURES28,
                      endpoint_features=endpoint, stock_aware=True, head_type="pressure")
    cfg = tr._v9_config(dict(hidden_dim=4, head_hidden_dim=5, embedding_dim=2, dropout=.1,
                             fixed_lr_schedule=[3e-4], max_epochs=1, fold_name="april_refit",
                             train_end="2024-03-31", val_start="2024-04-01", val_end="2024-04-30",
                             allowed_data_end="2024-04-30", output_dir=str(root), device="cpu"))
    cfg["fixed_epochs"] = 1
    indices = [bundle["feature_columns"].index(f) for f in features]
    metadata = bundle["metadata"]
    train = metadata.loc[metadata.split.eq("train")]
    val = metadata.loc[metadata.split.eq("val")]
    scalers = tr._v9_training_scalers(bundle["X"], train.row_id.to_numpy(), train.target_bps.to_numpy(), indices, 60)
    scalers["feature_columns"] = features
    spec = tr._v9_model_spec(experiment, cfg, len(config["tickers"]))
    torch.manual_seed(42)
    model = tr._v9_make_model(spec)
    dataset = tr.V9LazyWindows(bundle["X"], val, indices, 60)
    predictions = tr._v9_predict_model(model, tr._v9_loader(dataset, 128, torch.device("cpu")), scalers, torch.device("cpu"), 15.)
    fingerprint = tr._v9_bundle_fingerprint(bundle, 65536)
    payload, signature = tr._v9_training_identity(bundle, experiment, 42, cfg, fingerprint, 1, False)
    checkpoint = dict(kind="V9_GRU_L1", training_version=tr.V9_TRAINING_VERSION,
                      training_signature=signature, signature_payload=payload, model_spec=spec,
                      state_dict=model.state_dict(), feature_columns=features,
                      all_feature_columns=bundle["feature_columns"], encoder_feature_columns=base.BASE_FEATURES28,
                      endpoint_feature_columns=endpoint, scalers=scalers, preprocessor=pp,
                      ticker_mapping=pp["ticker_mapping"], data_fingerprint=fingerprint,
                      lookback_steps=60, clip_z=15., config=cfg, seed=42)
    torch.save(checkpoint, fit / "checkpoint.pt")
    table = val[["ticker", "session_date", "timestamp"]].copy()
    table["actual_bps"], table["predicted_bps"] = val.target_bps.to_numpy(), predictions
    table.to_csv(fit / "predictions.csv", index=False)
    record = dict(status="complete", experiment=experiment, seed=42, training_signature=signature,
                  file_sha256={name: _sha(fit / name) for name in ["checkpoint.pt", "predictions.csv"]})
    _json(fit / "complete.json", record)
    calibration = dict(alpha=.5, fit_period="2024-03", metadata_verified=True)
    _json(fit / "frozen_march_calibration.json", calibration)
    _json(root / "frozen_april_plan.json", {"calibrations": {f"{request.param}_seed42": calibration}})
    _json(root / "protocol.json", protocol)
    _json(root / "source_manifest.json", built["source_manifest"])
    return dict(root=root, fit=fit, paths=paths, config=config, protocol=protocol, schedule=schedule,
                modules=modules, table=table, base=tmp_path)


def test_native_feature_export_parity_and_past_only_eligibility(native_run):
    r = native_run
    out = r["base"] / "checkpoint_export"
    result = export_v10_bundle(r["fit"], out, mode="checkpoint", day_paths=r["paths"], config=r["config"])
    assert result["manifest"]["parity"]["passed"]
    assert result["manifest"]["parity"]["checked_endpoints"] == len(r["table"])
    exported_features = pd.read_parquet(out / "features.parquet")
    assert not any(c.startswith("target") or c in {"actual_bps", "accepted"} for c in exported_features)
    bundle = load_bundle(out, config_overrides={"threshold_bps": 1e6})
    t = pd.Timestamp("2024-04-02 09:41:00", tz="America/New_York").tz_convert("UTC")
    raw = pd.read_parquet(next(p for p in r["paths"] if p.stem == "2024-04-02"))
    endpoint = raw.loc[raw.ticker.eq("AAPL") & raw.timestamp.eq(t.tz_convert("America/New_York").tz_localize(None))]
    assert len(endpoint) == 1 and not endpoint.target_valid.iloc[0]
    assert not ((r["table"].ticker == "AAPL") & (r["table"].timestamp == endpoint.timestamp.iloc[0])).any()
    assert bundle.model.window_at("AAPL", t) is not None
    quote_history = bundle.quotes.loc[bundle.quotes.symbol.eq("AAPL") & bundle.quotes.timestamp.le(t)]
    assert np.isfinite(bundle.model.predict("AAPL", quote_history))
    engine = Engine(bundle.model, bundle.config)
    list(engine.replay(bundle.quotes))
    assert any(e["symbol"] == "AAPL" and e["timestamp"] == t.isoformat() for e in engine.predictions)
    assert not engine.summary()["open_inventory"]


def test_native_future_quote_changes_cannot_change_current_features(native_run):
    r = native_run
    first = r["base"] / "before_future_change"
    export_v10_bundle(r["fit"], first, mode="checkpoint", day_paths=r["paths"], config=r["config"])
    before = load_bundle(first)
    t = pd.Timestamp("2024-04-02 09:41:00", tz="America/New_York").tz_convert("UTC")
    expected = before.model.window_at("AAPL", t)
    source = Path(r["config"]["raw_cache_dir"]) / "2024-04-02" / "test_root_suffix_v2.parquet"
    raw = pd.read_parquet(source)
    future = raw.sym_root.eq("AAPL") & raw.time_m.gt("09:42:00")
    raw.loc[future, ["best_bid", "best_ask"]] += 20.
    raw.to_parquet(source, index=False)
    built = r["modules"]["data_pipeline"].build_feature_cache(r["config"], r["schedule"])
    _json(r["root"] / "source_manifest.json", built["source_manifest"])
    after_path = r["base"] / "after_future_change"
    export_v10_bundle(r["fit"], after_path, mode="checkpoint", day_paths=built["day_paths"], config=r["config"])
    after = load_bundle(after_path)
    np.testing.assert_array_equal(after.model.window_at("AAPL", t), expected)


def test_native_checkpoint_bundle_streams_end_to_end(native_run, monkeypatch):
    from fastapi.testclient import TestClient
    from hft.server import app
    r = native_run
    out = r["base"] / "socket_checkpoint"
    export_v10_bundle(r["fit"], out, mode="checkpoint", day_paths=r["paths"], config=r["config"])
    monkeypatch.setenv("HFT_BUNDLE", str(out))
    for key in ["HFT_DATA", "HFT_MODEL", "HFT_SIZE_MULTIPLIER", "HFT_MIN_DATE"]:
        monkeypatch.delenv(key, raising=False)
    ticks, predictions = 0, 0
    with TestClient(app) as client:
        with client.websocket_connect("/replay") as socket:
            socket.send_json({"speed": 10000, "threshold_bps": 1e6})
            assert socket.receive_json()["type"] == "start"
            while True:
                message = socket.receive_json()
                assert message["type"] != "error", message
                if message["type"] == "end":
                    assert not message["summary"]["open_inventory"]
                    break
                ticks += 1
                predictions += sum(e["type"] == "prediction" for e in message["events"])
    assert ticks == 240
    assert predictions > 0


def test_checkpoint_day_without_saved_forecasts_uses_separate_parity_day(native_run):
    r = native_run
    source = Path(r["config"]["raw_cache_dir"]) / "2024-04-02" / "test_root_suffix_v2.parquet"
    raw = pd.read_parquet(source)
    raw["date"] = "2024-04-03"
    raw.loc[raw.best_ask.le(raw.best_bid), "best_ask"] = raw.loc[raw.best_ask.le(raw.best_bid), "best_bid"] + .02
    day_dir = source.parent.parent / "2024-04-03"
    day_dir.mkdir()
    raw.to_parquet(day_dir / source.name, index=False)
    added_schedule = pd.DataFrame({
        "market_open": [pd.Timestamp("2024-04-03 09:30", tz="America/New_York").tz_convert("UTC")],
        "market_close": [pd.Timestamp("2024-04-03 09:50", tz="America/New_York").tz_convert("UTC")],
    }, index=pd.DatetimeIndex(["2024-04-03"], name="date"))
    schedule = pd.concat([r["schedule"], added_schedule]).sort_index()
    built = r["modules"]["data_pipeline"].build_feature_cache(r["config"], schedule)
    _json(r["root"] / "source_manifest.json", built["source_manifest"])
    # Keep the original saved forecasts: this newly selected day has none.
    assert not r["table"].timestamp.dt.strftime("%Y-%m-%d").eq("2024-04-03").any()
    out = r["base"] / "day_without_forecast_rows"
    result = export_v10_bundle(r["fit"], out, dates=["2024-04-03"], mode="checkpoint",
                               day_paths=built["day_paths"], config=r["config"])
    parity = result["manifest"]["parity"]
    assert parity["passed"] and parity["separate_reference_session"]
    assert parity["reference_dates"] == ["2024-04-02"]
    assert parity["checked_endpoints"] == len(r["table"])
    assert result["manifest"]["source_prediction_count"] == 0
    assert pd.read_csv(out / "forecasts.csv").empty
    assert not (out / "parity_reference.parquet").exists()
    bundle = load_bundle(out, config_overrides={"threshold_bps": 1e6})
    assert set(bundle.quotes.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")) == {"2024-04-03"}
    engine = Engine(bundle.model, bundle.config)
    list(engine.replay(bundle.quotes))
    assert engine.predictions
    assert {event["symbol"] for event in engine.predictions} == {"AAPL", "MSFT"}


def test_checkpoint_universe_does_not_depend_on_saved_forecast_symbols(native_run):
    r = native_run
    retained = r["table"].loc[r["table"].ticker.eq("AAPL")]
    retained.to_csv(r["fit"] / "predictions.csv", index=False)
    record = json.loads((r["fit"] / "complete.json").read_text())
    record["file_sha256"]["predictions.csv"] = _sha(r["fit"] / "predictions.csv")
    _json(r["fit"] / "complete.json", record)
    out = r["base"] / "declared_symbol_universe"
    result = export_v10_bundle(r["fit"], out, mode="checkpoint", day_paths=r["paths"], config=r["config"])
    assert result["manifest"]["symbols"] == ["AAPL", "MSFT"]
    assert set(pd.read_csv(out / "forecasts.csv").symbol) == {"AAPL"}
    assert set(pd.read_parquet(out / "features.parquet").symbol) == {"AAPL", "MSFT"}
    bundle = load_bundle(out, config_overrides={"threshold_bps": 1e6})
    assert set(bundle.quotes.symbol) == {"AAPL", "MSFT"}
    engine = Engine(bundle.model, bundle.config)
    list(engine.replay(bundle.quotes))
    assert {event["symbol"] for event in engine.predictions} == {"AAPL", "MSFT"}
