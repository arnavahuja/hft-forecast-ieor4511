import hashlib
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hft.bundle import load_bundle
from hft.cli import main
from hft.engine import Config
from hft.server import app


@pytest.fixture
def bundle_dir(tmp_path):
    directory = tmp_path / "bundle"
    directory.mkdir()
    timestamps = pd.date_range("2024-04-01 09:40", periods=61, freq="5s", tz="America/New_York").tz_convert("UTC")
    pd.DataFrame({"timestamp": timestamps, "symbol": "AAPL", "bid": 100., "ask": 100.02,
                  "bid_size": 1000., "ask_size": 1000.}).to_csv(directory / "quotes.csv", index=False)
    pd.DataFrame({"timestamp": timestamps[::12], "symbol": "AAPL", "prediction_bps": 10.,
                  "available_at": timestamps[::12]}).to_csv(directory / "forecasts.csv", index=False)
    config = {**Config().__dict__, "quantity": 40, "max_position": 40, "threshold_bps": 1.5}
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "manifest.json").write_text(json.dumps({"schema_version": 1, "size_unit": "shares",
        "source": "V10 development replay", "model_name": "April calibrated GRU", "evaluation_role": "development",
        "warnings": ["April is development data."]}))
    return directory


def test_load_april_bundle_preserves_sizes_and_config(bundle_dir):
    bundle = load_bundle(bundle_dir)
    assert len(bundle.quotes) == 61
    assert bundle.quotes.bid_size.iloc[0] == 1000
    assert bundle.quotes.timestamp.iloc[0].hour == 13
    assert bundle.config.quantity == 40
    assert bundle.model.name == "April calibrated GRU"
    assert bundle.model.predict("AAPL", bundle.quotes.iloc[:1]) == 10


def test_loader_rejects_labels_in_forecast_csv(bundle_dir):
    path = bundle_dir / "forecasts.csv"
    forecasts = pd.read_csv(path)
    forecasts["actual_bps"] = 999
    forecasts.to_csv(path, index=False)
    with pytest.raises(ValueError, match="without target labels"):
        load_bundle(bundle_dir)


def test_loader_rejects_unmatched_or_unavailable_forecasts(bundle_dir):
    path = bundle_dir / "forecasts.csv"
    forecasts = pd.read_csv(path)
    forecasts["available_at"] = pd.to_datetime(forecasts.available_at) + pd.Timedelta(seconds=5)
    forecasts.to_csv(path, index=False)
    with pytest.raises(ValueError, match="available_at == timestamp"):
        load_bundle(bundle_dir)
    forecasts["available_at"] = forecasts.timestamp
    forecasts["symbol"] = "MISSING"
    forecasts.to_csv(path, index=False)
    with pytest.raises(ValueError, match="no matching quote"):
        load_bundle(bundle_dir)


def test_explicit_min_date_filter_and_decision_schedule(bundle_dir):
    with pytest.raises(ValueError, match="minimum-date"):
        load_bundle(bundle_dir, min_date="2024-07-01")
    with pytest.raises(ValueError, match="align"):
        load_bundle(bundle_dir, config_overrides={"decision_phase_s": 5})


def test_cli_bundle_runs_april_without_july_override(bundle_dir, tmp_path, capsys):
    out = tmp_path / "run"
    main(["--bundle", str(bundle_dir), "--out", str(out)])
    result = json.loads((out / "summary.json").read_text())
    assert result["predictions"] > 0
    assert result["model"] == "April calibrated GRU"
    assert result["config"]["quantity"] == 40
    assert result["bundle_manifest"]["evaluation_role"] == "development"
    assert not result["open_inventory"]
    assert result["net_pnl"] < 0


def test_cli_rejects_mixed_bundle_data_arguments(bundle_dir):
    with pytest.raises(SystemExit):
        main(["--bundle", str(bundle_dir), "--model", "zero"])


def test_websocket_uses_exported_bundle_and_overrides(bundle_dir, monkeypatch):
    monkeypatch.setenv("HFT_BUNDLE", str(bundle_dir))
    for name in ("HFT_DATA", "HFT_MODEL", "HFT_SIZE_MULTIPLIER", "HFT_MIN_DATE"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(app) as client:
        info = client.get("/info").json()
        assert info["config"]["quantity"] == 40
        assert info["evaluation_role"] == "development"
        with client.websocket_connect("/replay") as socket:
            socket.send_json({"speed": 10000, "quantity": 20})
            start = socket.receive_json()
            assert start["type"] == "start"
            assert start["config"]["quantity"] == 20
            assert start["config"]["threshold_bps"] == 1.5
            ticks = []
            while True:
                message = socket.receive_json()
                assert message["type"] != "error", message
                if message["type"] == "end":
                    assert not message["summary"]["open_inventory"]
                    break
                ticks.append(message)
            assert len(ticks) == 61


def test_bundle_requires_normalized_share_units(bundle_dir):
    path = bundle_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["size_unit"] = "lots"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="shares"):
        load_bundle(bundle_dir)


def test_checkpoint_mode_requires_its_files(bundle_dir):
    path = bundle_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["mode"] = "checkpoint"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint.pt"):
        load_bundle(bundle_dir)


def _update_manifest(bundle_dir, **changes):
    path = bundle_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(changes)
    path.write_text(json.dumps(manifest))


def _hashes(bundle_dir):
    return {name: hashlib.sha256((bundle_dir / name).read_bytes()).hexdigest()
            for name in ("quotes.csv", "forecasts.csv", "config.json")}


def test_declared_bundle_hashes_verified_before_replay(bundle_dir):
    _update_manifest(bundle_dir, bundle_sha256=_hashes(bundle_dir))
    assert len(load_bundle(bundle_dir).quotes) == 61
    path = bundle_dir / "quotes.csv"
    quotes = pd.read_csv(path)
    quotes.loc[0, "bid_size"] = 9999
    quotes.to_csv(path, index=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch: quotes.csv"):
        load_bundle(bundle_dir)


def test_hash_manifest_cannot_name_arbitrary_paths_or_omit_core_files(bundle_dir):
    hashes = _hashes(bundle_dir)
    _update_manifest(bundle_dir, bundle_sha256={**hashes, "../outside.txt": "0" * 64})
    with pytest.raises(ValueError, match="fixed known"):
        load_bundle(bundle_dir)
    _update_manifest(bundle_dir, bundle_sha256={"quotes.csv": hashes["quotes.csv"]})
    with pytest.raises(ValueError, match="missing required"):
        load_bundle(bundle_dir)


def test_calibration_cannot_be_removed_from_checkpoint_mode(bundle_dir):
    # Placeholder model files are enough: calibration must be checked before model load.
    (bundle_dir / "checkpoint.pt").write_bytes(b"placeholder")
    (bundle_dir / "features.parquet").write_bytes(b"placeholder")
    _update_manifest(bundle_dir, mode="checkpoint", calibrated=True, calibration_alpha=0.5)
    with pytest.raises(ValueError, match="missing calibration.json"):
        load_bundle(bundle_dir)


def test_raw_bundle_rejects_stray_or_mislabelled_calibration(bundle_dir):
    (bundle_dir / "calibration.json").write_text(json.dumps({
        "alpha": 0.5, "fit_period": "2024-03", "metadata_verified": True}))
    _update_manifest(bundle_dir, calibrated=False)
    with pytest.raises(ValueError, match="stray calibration.json"):
        load_bundle(bundle_dir)
    _update_manifest(bundle_dir, calibrated=True, calibration_alpha=0.6)
    with pytest.raises(ValueError, match="differs from calibration.json"):
        load_bundle(bundle_dir)


def test_empty_audit_forecasts_allowed_only_in_checkpoint_mode(bundle_dir, monkeypatch):
    pd.DataFrame(columns=["timestamp", "symbol", "prediction_bps", "available_at"]).to_csv(
        bundle_dir / "forecasts.csv", index=False)
    with pytest.raises(ValueError, match="no forecasts"):
        load_bundle(bundle_dir)
    (bundle_dir / "checkpoint.pt").write_bytes(b"placeholder")
    (bundle_dir / "features.parquet").write_bytes(b"placeholder")
    _update_manifest(bundle_dir, mode="checkpoint", calibrated=False)
    from types import SimpleNamespace
    from hft import v10_model
    checkpoint_model = SimpleNamespace(name="checkpoint test")
    monkeypatch.setattr(v10_model, "V10CheckpointModel", lambda *a, **kw: checkpoint_model)
    bundle = load_bundle(bundle_dir)
    assert bundle.model is checkpoint_model
    assert len(bundle.quotes) == 61
