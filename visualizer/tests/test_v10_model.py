"""Checkpoint adapter tests. Set V10_NOTEBOOK to test the original source too.

The optional parity test extracts only _v9_make_model by AST; it never executes
notebook cells, mounts Drive, downloads data, or trains a forecasting model.
All checkpoint weights used here are synthetic testing fixtures.
"""
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from hft.v10_model import BASE_FEATURES28, V10CheckpointModel, V10Predictor, _make_model


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@pytest.fixture
def fixture_files(tmp_path):
    features = BASE_FEATURES28 + ["ret_15m_bps"]
    endpoint = ["spread_bps", "imbalance", "ret_15m_bps"]
    spec = dict(input_dim=len(features), hidden_dim=4, dropout=0.3,
                stock_aware=True, embedding_dim=2, n_stocks=2, num_layers=2,
                head_type="pressure", head_hidden_dim=5, head_dropout=0.7,
                feature_columns=features, encoder_feature_columns=BASE_FEATURES28,
                endpoint_feature_columns=endpoint,
                encoder_indices=list(range(28)), endpoint_indices=[features.index(f) for f in endpoint])
    experiment = dict(name="synthetic_test", features=features, encoder_features=BASE_FEATURES28,
                      endpoint_features=endpoint, stock_aware=True, head_type="pressure")
    signature_payload = {"experiment": experiment}
    torch.manual_seed(59)
    reference = _make_model(spec)
    mapping = {"AAPL": 0, "MSFT": 1}
    cp = dict(kind="V9_GRU_L1", model_spec=spec, state_dict=reference.state_dict(),
              feature_columns=features, all_feature_columns=features,
              encoder_feature_columns=BASE_FEATURES28, endpoint_feature_columns=endpoint,
              scalers=dict(feature_columns=features, x_mean=np.linspace(-0.5, 0.5, len(features)).tolist(),
                           x_std=np.linspace(0.5, 1.5, len(features)).tolist(), y_mean=2.5, y_std=3.),
              preprocessor={"ticker_mapping": mapping}, ticker_mapping=mapping,
              signature_payload=signature_payload, training_signature=digest(signature_payload),
              lookback_steps=60, clip_z=15.)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(cp, checkpoint)
    times = pd.date_range("2024-04-02 09:30:05", periods=100, freq="5s", tz="America/New_York").tz_convert("UTC")
    frame = pd.DataFrame(np.random.default_rng(81).normal(size=(100, len(features))), columns=features)
    frame.insert(0, "timestamp", times)
    frame.insert(1, "symbol", "AAPL")
    feature_path = tmp_path / "features.parquet"
    frame.to_parquet(feature_path, index=False)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"alpha": 0.25, "fit_period": "2024-03", "metadata_verified": True}))
    return checkpoint, feature_path, calibration, cp, frame


def test_checkpoint_matches_original_notebook_model(fixture_files):
    notebook = os.environ.get("V10_NOTEBOOK")
    if not notebook:
        pytest.skip("Set V10_NOTEBOOK to verify against the original embedded source")
    source = json.loads(Path(notebook).read_text())
    cells = ["".join(c.get("source", [])) for c in source["cells"] if c.get("cell_type") == "code"]
    cell = next(s for s in cells if "def _v9_make_model(" in s)
    if cell.startswith("%%writefile"):
        cell = cell.split("\n", 1)[1]
    node = next(n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef) and n.name == "_v9_make_model")
    context = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "original_notebook_model", "exec"), context)
    checkpoint, _, calibration, cp, _ = fixture_files
    reference = context["_v9_make_model"](cp["model_spec"])
    reference.load_state_dict(cp["state_dict"], strict=True)
    reference.eval()
    x = np.random.default_rng(35).normal(size=(4, 60, len(cp["feature_columns"]))).astype(np.float32) * 100
    symbols, ticker_ids = ["AAPL", "MSFT", "MSFT", "AAPL"], torch.tensor([0, 1, 1, 0])
    scalers = cp["scalers"]
    mean = torch.tensor(scalers["x_mean"], dtype=torch.float32).view(1, 1, -1)
    std = torch.tensor(scalers["x_std"], dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        expected = (reference(((torch.from_numpy(x) - mean) / std).clamp(-15, 15), ticker_ids)
                    * scalers["y_std"] + scalers["y_mean"]).numpy()
    predictor = V10Predictor(checkpoint, calibration)
    np.testing.assert_allclose(predictor.predict_windows(x, symbols, calibrated=False), expected, rtol=2e-6, atol=1e-5)
    np.testing.assert_allclose(predictor.predict_windows(x, symbols), expected.astype(np.float64) * 0.25, rtol=2e-6, atol=1e-5)


def test_target_inverse_scale_and_frozen_alpha(fixture_files):
    checkpoint, _, calibration, cp, _ = fixture_files
    for key, tensor in cp["state_dict"].items():
        if key not in {"encoder_indices", "endpoint_indices"}:
            tensor.zero_()
    cp["state_dict"]["head.4.bias"].fill_(2.)
    torch.save(cp, checkpoint)
    predictor = V10Predictor(checkpoint, calibration)
    x = np.ones((2, 60, len(cp["feature_columns"])), dtype=np.float32)
    np.testing.assert_array_equal(predictor.predict_windows(x, ["AAPL", "MSFT"], calibrated=False), [8.5, 8.5])
    np.testing.assert_array_equal(predictor.predict_windows(x, ["AAPL", "MSFT"]), [2.125, 2.125])


def test_checkpoint_uses_only_past_feature_rows(fixture_files):
    checkpoint, feature_path, calibration, _, frame = fixture_files
    model = V10CheckpointModel(checkpoint, feature_path, calibration)
    current = frame.timestamp.iloc[70]
    history = frame.loc[:70, ["timestamp", "symbol"]]
    before = model.predict("AAPL", history)
    assert before is not None
    modified = frame.copy()
    modified.loc[71:, BASE_FEATURES28] = 1e9
    modified.to_parquet(feature_path, index=False)
    alternate = V10CheckpointModel(checkpoint, feature_path, calibration)
    assert alternate.predict("AAPL", history) == before
    assert model.predict("AAPL", history) == before  # dropout must be disabled
    assert model.window_at("AAPL", current).shape == (60, 29)


def test_missing_warmup_and_exact_endpoint(fixture_files):
    checkpoint, feature_path, _, _, frame = fixture_files
    model = V10CheckpointModel(checkpoint, feature_path)
    assert model.window_at("AAPL", frame.timestamp.iloc[58]) is None
    assert model.window_at("AAPL", frame.timestamp.iloc[59]) is not None
    assert model.window_at("AAPL", frame.timestamp.iloc[59] + pd.Timedelta(seconds=1)) is None
    assert model.window_at("AAPL", frame.timestamp.iloc[-1] + pd.Timedelta(seconds=5)) is None


@pytest.mark.parametrize("problem", ["gap", "nan", "infinity"])
def test_invalid_history_is_not_compressed_or_imputed_at_inference(fixture_files, problem):
    checkpoint, feature_path, _, _, frame = fixture_files
    if problem == "gap":
        frame = frame.drop(index=30)
    else:
        frame.loc[30, "vol_5m_bps"] = np.nan if problem == "nan" else np.inf
    frame.to_parquet(feature_path, index=False)
    model = V10CheckpointModel(checkpoint, feature_path)
    assert model.window_at("AAPL", frame.timestamp.iloc[70]) is None
    assert model.window_at("AAPL", frame.timestamp.iloc[-1]) is not None


def test_window_cannot_cross_session_boundary(fixture_files):
    checkpoint, feature_path, _, _, frame = fixture_files
    first, second = frame.iloc[:30].copy(), frame.iloc[30:60].copy()
    second["timestamp"] = first.timestamp.to_numpy() + pd.Timedelta(days=1)
    combined = pd.concat([first, second], ignore_index=True)
    combined.to_parquet(feature_path, index=False)
    model = V10CheckpointModel(checkpoint, feature_path)
    assert model.window_at("AAPL", combined.timestamp.iloc[-1]) is None


@pytest.mark.parametrize("problem", ["label", "naive", "unknown", "duplicate"])
def test_feature_tape_rejects_ambiguous_or_label_inputs(fixture_files, problem):
    checkpoint, feature_path, _, _, frame = fixture_files
    if problem == "label":
        frame["actual_bps"] = 0.
    elif problem == "naive":
        frame.timestamp = frame.timestamp.dt.tz_localize(None)
    elif problem == "unknown":
        frame.symbol = "UNKNOWN"
    else:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_parquet(feature_path, index=False)
    with pytest.raises(ValueError):
        V10CheckpointModel(checkpoint, feature_path)


@pytest.mark.parametrize("problem", ["signature", "scaler_order", "zero_scale", "buffer_indices", "ticker_mapping"])
def test_rejects_inconsistent_checkpoint(fixture_files, problem):
    checkpoint, _, _, cp, _ = fixture_files
    if problem == "signature":
        cp["training_signature"] = "wrong"
    elif problem == "scaler_order":
        cp["scalers"]["feature_columns"] = list(reversed(cp["feature_columns"]))
    elif problem == "zero_scale":
        cp["scalers"]["x_std"][0] = 0.
    elif problem == "buffer_indices":
        cp["state_dict"]["encoder_indices"][0] = 1
    else:
        cp["ticker_mapping"] = {"AAPL": 1, "MSFT": 0}
    torch.save(cp, checkpoint)
    with pytest.raises(ValueError):
        V10Predictor(checkpoint)


def test_zero_calibration_means_zero_forecast(fixture_files):
    checkpoint, feature_path, calibration, _, frame = fixture_files
    calibration.write_text(json.dumps({"alpha": 0., "fit_period": "2024-03", "metadata_verified": True}))
    model = V10CheckpointModel(checkpoint, feature_path, calibration)
    assert model.predict("AAPL", frame.iloc[:60][["timestamp", "symbol"]]) == 0.


def test_unknown_symbol_and_naive_clock_rejected_at_call(fixture_files):
    checkpoint, feature_path, _, _, frame = fixture_files
    model = V10CheckpointModel(checkpoint, feature_path)
    with pytest.raises(ValueError, match="Unknown"):
        model.window_at("NEW", frame.timestamp.iloc[-1])
    with pytest.raises(ValueError, match="timezone"):
        model.window_at("AAPL", frame.timestamp.iloc[-1].tz_localize(None))
