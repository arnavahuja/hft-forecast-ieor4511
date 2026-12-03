"""Run the notebook's frozen V10 GRU against causal, precomputed feature rows.

V10 deliberately keeps the checkpoint tag ``V9_GRU_L1``. This module reconstructs
that exact architecture; it does not relax the notebook's research-bundle
fingerprint checker. Forward inference is a separate API with frozen feature
order, preprocessing, scaling and ticker identifiers.

The feature tape must be built with the original, frozen V10 feature pipeline.
Features are precomputed; neural inference happens during replay. This module
does not measure feature-generation latency or prove that arbitrary supplied
feature values are causal. It never consumes labels or future target validity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


BASE_FEATURES28 = [
    "ret_5s_bps", "ret_15s_bps", "ret_60s_bps", "ret_120s_bps",
    "vol_1m_bps", "vol_5m_bps", "spread_bps", "spread_change_bps",
    "imbalance", "imbalance_change", "microprice_dev_bps",
    "microprice_change_bps", "log_bid_size", "log_ask_size",
    "bid_size_change", "ask_size_change", "sampled_ofi_norm",
    "log_quote_updates", "quote_age_s", "tod_sin", "tod_cos",
    "imbalance_mean_60s", "ofi_mean_30s", "ofi_mean_60s",
    "spread_relative_60s", "quote_intensity_60s", "bid_size_stock_z",
    "ask_size_stock_z",
]


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Checkpoint inference needs PyTorch. Install it with "
            "'python -m pip install torch'. Frozen forecast replay does not need it."
        ) from exc
    return torch


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def _validate_spec(spec, features):
    if spec.get("feature_columns") != features or spec.get("input_dim") != len(features):
        raise ValueError("Checkpoint model_spec does not match feature order")
    if spec.get("num_layers") != 2:
        raise ValueError("V10 uses exactly two GRU layers")
    for feature_key, index_key in [
        ("encoder_feature_columns", "encoder_indices"),
        ("endpoint_feature_columns", "endpoint_indices"),
    ]:
        names, indices = spec.get(feature_key), spec.get(index_key)
        if not isinstance(names, list) or not isinstance(indices, list):
            raise ValueError(f"Missing model {feature_key}/{index_key}")
        if len(names) != len(indices) or len(set(indices)) != len(indices):
            raise ValueError(f"Invalid model {index_key}")
        if any(type(i) is not int or i < 0 or i >= len(features) for i in indices):
            raise ValueError(f"Out-of-range model {index_key}")
        if [features[i] for i in indices] != names:
            raise ValueError(f"Model {index_key} does not match feature names")
    if spec["encoder_feature_columns"] != BASE_FEATURES28:
        raise ValueError("This adapter requires V10's original 28-feature encoder")
    if spec.get("head_type") != "pressure" or not spec["endpoint_indices"]:
        raise ValueError("This adapter requires the V10 pressure prediction head")
    if spec.get("stock_aware") is not True:
        raise ValueError("V10 uses the saved stock embedding")
    for field in ["hidden_dim", "embedding_dim", "n_stocks", "head_hidden_dim"]:
        if type(spec.get(field)) is not int or spec[field] < 1:
            raise ValueError(f"Invalid architecture field {field}")
    for field in ["dropout", "head_dropout"]:
        if not np.isfinite(spec.get(field, np.nan)) or not 0 <= spec[field] < 1:
            raise ValueError(f"Invalid architecture field {field}")


def _make_model(spec):
    """Exact state-dict names and operations of notebook _v9_make_model."""
    torch = _torch()
    nn = torch.nn

    class L1GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("encoder_indices", torch.tensor(spec["encoder_indices"], dtype=torch.long))
            self.register_buffer("endpoint_indices", torch.tensor(spec["endpoint_indices"], dtype=torch.long))
            self.encoder = nn.GRU(
                len(spec["encoder_indices"]), spec["hidden_dim"], num_layers=2,
                batch_first=True, dropout=spec["dropout"],
            )
            self.stock_aware = spec["stock_aware"]
            self.head_type = spec["head_type"]
            width = spec["hidden_dim"] + len(spec["endpoint_indices"])
            self.stock_embedding = nn.Embedding(spec["n_stocks"], spec["embedding_dim"])
            width += spec["embedding_dim"]
            self.head = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, spec["head_hidden_dim"]),
                nn.ReLU(), nn.Dropout(spec["head_dropout"]),
                nn.Linear(spec["head_hidden_dim"], 1),
            )

        def forward(self, features, ticker_ids):
            encoded, _ = self.encoder(features.index_select(2, self.encoder_indices))
            parts = [encoded[:, -1, :],
                     features[:, -1, :].index_select(1, self.endpoint_indices),
                     self.stock_embedding(ticker_ids)]
            return self.head(torch.cat(parts, dim=-1)).squeeze(-1)

    return L1GRU()


class V10Predictor:
    """Frozen CPU inference on unstandardized V10 feature windows.

    ``predict_windows(windows, symbols, calibrated=False)`` returns the raw bps
    forecasts used by the notebook for parity checking. With calibrated=True
    (the default), the separate frozen March alpha is applied afterward.
    """

    def __init__(self, checkpoint_path, calibration_path=None):
        torch = _torch()
        # No weights_only=False or arbitrary-pickle fallback is permitted.
        self.checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        cp = self.checkpoint
        if not isinstance(cp, dict) or cp.get("kind") != "V9_GRU_L1":
            raise ValueError("Expected the V9_GRU_L1 checkpoint written by V10")
        if not cp.get("signature_payload") or _digest(cp["signature_payload"]) != cp.get("training_signature"):
            raise ValueError("Checkpoint training signature is inconsistent")
        self.feature_columns = list(cp.get("feature_columns", []))
        if not self.feature_columns or len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("Checkpoint feature names must be nonempty and unique")
        self.lookback_steps = int(cp.get("lookback_steps", 0))
        if self.lookback_steps != 60:
            raise ValueError("V10 requires exactly 60 five-second steps")
        spec = cp["model_spec"]
        _validate_spec(spec, self.feature_columns)
        for field in ["encoder_feature_columns", "endpoint_feature_columns"]:
            if cp.get(field) != spec[field]:
                raise ValueError(f"Checkpoint {field} and model_spec disagree")
        signed = cp["signature_payload"].get("experiment", {})
        for experiment_field, spec_field in [
            ("features", "feature_columns"), ("encoder_features", "encoder_feature_columns"),
            ("endpoint_features", "endpoint_feature_columns"),
            ("stock_aware", "stock_aware"), ("head_type", "head_type"),
        ]:
            if signed.get(experiment_field) != spec[spec_field]:
                raise ValueError("Checkpoint architecture disagrees with its recorded experiment")
        self.ticker_mapping = cp.get("ticker_mapping", {})
        if not isinstance(self.ticker_mapping, dict) or not self.ticker_mapping:
            raise ValueError("Missing checkpoint ticker_mapping")
        if (any(not isinstance(k, str) or type(v) is not int for k, v in self.ticker_mapping.items())
                or set(self.ticker_mapping.values()) != set(range(len(self.ticker_mapping)))
                or len(self.ticker_mapping) != spec["n_stocks"]):
            raise ValueError("Invalid saved ticker identifiers")
        if cp.get("preprocessor", {}).get("ticker_mapping") != self.ticker_mapping:
            raise ValueError("Checkpoint preprocessing and model ticker identifiers disagree")
        scalers = cp["scalers"]
        if scalers.get("feature_columns") != self.feature_columns:
            raise ValueError("Checkpoint scaler feature order disagrees with the model")
        self.x_mean = np.asarray(scalers["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(scalers["x_std"], dtype=np.float32)
        if (self.x_mean.shape != (len(self.feature_columns),)
                or self.x_std.shape != self.x_mean.shape
                or not np.isfinite(self.x_mean).all()
                or not np.isfinite(self.x_std).all() or (self.x_std <= 0).any()):
            raise ValueError("Invalid frozen input scalers")
        self.y_mean, self.y_std = float(scalers["y_mean"]), float(scalers["y_std"])
        self.clip_z = float(cp["clip_z"])
        if not np.isfinite([self.y_mean, self.y_std, self.clip_z]).all() or min(self.y_std, self.clip_z) <= 0:
            raise ValueError("Invalid target scale or clipping bound")
        self.alpha = 1.0
        if calibration_path is not None:
            calibration = json.loads(Path(calibration_path).read_text())
            self.alpha = float(calibration["alpha"])
            if not np.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
                raise ValueError("Frozen calibration alpha must lie in [0,1]")
            if calibration.get("fit_period") != "2024-03" or calibration.get("metadata_verified") is not True:
                raise ValueError("Use the notebook's verified frozen March calibration")
        self.model = _make_model(spec)
        self.model.load_state_dict(cp["state_dict"], strict=True)
        for key in ["encoder_indices", "endpoint_indices"]:
            if getattr(self.model, key).detach().cpu().tolist() != spec[key]:
                raise ValueError(f"State-dict {key} disagrees with model_spec")
        self.model.eval()
        self._xm = torch.tensor(self.x_mean).view(1, 1, -1)
        self._xs = torch.tensor(self.x_std).view(1, 1, -1)

    def predict_windows(self, windows, symbols: Sequence[str], calibrated=True):
        """Infer a batch shaped (N,60,F) in checkpoint.feature_columns order."""
        torch = _torch()
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.lookback_steps, len(self.feature_columns)):
            raise ValueError("Feature windows must have shape (N,60,checkpoint feature count)")
        symbols = list(symbols)
        if len(symbols) != len(x):
            raise ValueError("Window count and symbol count differ")
        unknown = sorted(set(symbols) - set(self.ticker_mapping))
        if unknown:
            raise ValueError(f"Unknown checkpoint tickers: {unknown}")
        if not np.isfinite(x).all():
            raise ValueError("Inference windows must contain finite frozen-preprocessed features")
        if not len(x):
            return np.empty(0, dtype=np.float64 if calibrated else np.float32)
        with torch.inference_mode():
            features = torch.from_numpy(np.array(x, dtype=np.float32, order="C", copy=True))
            ids = torch.tensor([self.ticker_mapping[s] for s in symbols], dtype=torch.long)
            normalized = ((features - self._xm) / self._xs).clamp(-self.clip_z, self.clip_z)
            raw = self.model(normalized, ids) * self.y_std + self.y_mean
            values = raw.cpu().numpy().astype(np.float32, copy=False)
        if not np.isfinite(values).all():
            raise FloatingPointError("Checkpoint produced nonfinite forecasts")
        # Notebook apply_calibration casts to float64; match that behavior.
        return values.astype(np.float64) * self.alpha if calibrated else values


class V10CheckpointModel:
    """Model protocol adapter: neural inference over precomputed causal features.

    A full, unfiltered five-second tape preserves gaps and missing history.
    Only exact-time, same-session, consecutive 60-row windows may be scored.
    Saved prediction/label files are never consulted for eligibility.
    """
    name = "V10 checkpoint inference / precomputed causal features"

    def __init__(self, checkpoint_path, features_path, calibration_path=None):
        self.predictor = V10Predictor(checkpoint_path, calibration_path)
        try:
            frame = pd.read_parquet(features_path)
        except ImportError as exc:
            raise ImportError("Reading V10 features requires 'python -m pip install pyarrow'") from exc
        expected = {"timestamp", "symbol", *self.predictor.feature_columns}
        if set(frame.columns) != expected:
            missing, extra = sorted(expected - set(frame.columns)), sorted(set(frame.columns) - expected)
            raise ValueError(f"Feature tape must contain only timestamps, symbols and model inputs; missing={missing}, extra={extra}")
        if frame.empty or frame.symbol.isna().any() or frame.timestamp.isna().any():
            raise ValueError("Feature tape must be nonempty with valid symbol/timestamps")
        if not frame.timestamp.map(lambda v: pd.Timestamp(v).tzinfo is not None).all():
            raise ValueError("Feature timestamps must include a timezone; convert notebook New York time explicitly")
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
        frame["symbol"] = frame.symbol.astype(str)
        unknown = sorted(set(frame.symbol) - set(self.predictor.ticker_mapping))
        if unknown:
            raise ValueError(f"Feature tape contains unknown checkpoint tickers: {unknown}")
        if frame.duplicated(["timestamp", "symbol"]).any():
            raise ValueError("Duplicate feature timestamp/symbol")
        self._series = {}
        for symbol, group in frame.groupby("symbol", sort=False):
            group = group.sort_values("timestamp", kind="stable")
            times = pd.DatetimeIndex(group.timestamp)
            ns = times.as_unit("ns").asi8
            if np.any(ns % (5 * 10**9)):
                raise ValueError("V10 features must lie on the five-second timestamp grid")
            local = times.tz_convert("America/New_York")
            seconds = local.hour * 3600 + local.minute * 60 + local.second
            if np.any((seconds <= 9 * 3600 + 30 * 60) | (seconds > 16 * 3600)):
                raise ValueError("V10 feature rows must use regular-session snapshots")
            values = group.loc[:, self.predictor.feature_columns].to_numpy(dtype=np.float32)
            self._series[symbol] = (ns, local.date, values)

    def window_at(self, symbol, timestamp):
        """Return a copy of the causal window or None for missing/invalid history."""
        if symbol not in self.predictor.ticker_mapping:
            raise ValueError(f"Unknown checkpoint ticker: {symbol}")
        timestamp = pd.Timestamp(timestamp)
        if timestamp.tzinfo is None:
            raise ValueError("Replay timestamp must include its timezone")
        if symbol not in self._series:
            return None
        times, days, values = self._series[symbol]
        ns = timestamp.tz_convert("UTC").as_unit("ns").value
        end = int(np.searchsorted(times, ns, side="right"))
        begin = end - self.predictor.lookback_steps
        if begin < 0 or times[end - 1] != ns:
            return None
        if days[begin] != days[end - 1] or not np.all(np.diff(times[begin:end]) == 5 * 10**9):
            return None
        block = values[begin:end]
        if not np.isfinite(block).all():
            return None
        return np.array(block, dtype=np.float32, order="C", copy=True)

    def predict(self, symbol, history):
        if len(history) == 0:
            return None
        if "symbol" in history and not history.symbol.eq(symbol).all():
            raise ValueError("History contains a different symbol")
        window = self.window_at(symbol, history.timestamp.iloc[-1])
        if window is None:
            return None
        return float(self.predictor.predict_windows(window[None], [symbol])[0])
