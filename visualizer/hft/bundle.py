"""Load an explicit V10 replay export, including its configuration and provenance.

Only fixed filenames are read; manifest values never select Python modules or
arbitrary input paths. Checkpoint mode requires optional PyTorch dependencies.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

from .data import COLS, load_quotes
from .engine import Config
from .models import ForecastTape, Model


@dataclass
class ReplayBundle:
    quotes: pd.DataFrame
    model: Model
    config: Config
    manifest: dict


def _json_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{Path(path).name} must contain a JSON object")
    return value


def _calibration_state(root, manifest):
    """Do not silently change the model by dropping/adding a calibration file."""
    calibrated = manifest.get("calibrated", False)
    if type(calibrated) is not bool:
        raise ValueError("Bundle calibrated flag must be a boolean")
    path = root / "calibration.json"
    if calibrated and not path.is_file():
        raise ValueError("Calibrated bundle is missing calibration.json")
    if not calibrated and path.exists():
        raise ValueError("Raw bundle must not contain a stray calibration.json")
    if calibrated:
        calibration = _json_object(path)
        alpha = float(calibration.get("alpha", float("nan")))
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("Bundle calibration alpha must lie in [0,1]")
        if calibration.get("fit_period") != "2024-03" or calibration.get("metadata_verified") is not True:
            raise ValueError("Bundle requires the verified frozen March calibration")
        if "calibration_alpha" in manifest and float(manifest["calibration_alpha"]) != alpha:
            raise ValueError("Manifest calibration_alpha differs from calibration.json")
    elif "calibration_alpha" in manifest and float(manifest["calibration_alpha"]) != 1.0:
        raise ValueError("Raw bundle calibration_alpha must be 1")


def _verify_bundle_hashes(root, manifest):
    """Validate export integrity; never read a path supplied by the manifest."""
    if "bundle_sha256" not in manifest:
        return  # Compatibility with early manually assembled bundles.
    declared = manifest["bundle_sha256"]
    allowed = {"quotes.csv", "forecasts.csv", "config.json", "checkpoint.pt",
               "features.parquet", "calibration.json"}
    if not isinstance(declared, dict) or not set(declared).issubset(allowed):
        raise ValueError("bundle_sha256 must map only fixed known bundle filenames to hashes")
    required = {"quotes.csv", "forecasts.csv", "config.json"}
    if manifest.get("mode", "forecasts") == "checkpoint":
        required.update({"checkpoint.pt", "features.parquet"})
    if manifest.get("calibrated", False):
        required.add("calibration.json")
    if not required.issubset(declared):
        raise ValueError(f"bundle_sha256 is missing required files: {sorted(required-set(declared))}")
    for name, expected in declared.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            raise ValueError(f"Invalid bundle SHA-256 for {name}")
        path = root / name
        if not path.is_file() or path.resolve().parent != root:
            raise ValueError(f"Hashed bundle file is missing or outside the bundle: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected.lower():
            raise ValueError(f"Bundle SHA-256 mismatch: {name}; re-export the bundle")


def bundle_info(directory):
    """Read display/configuration metadata without loading quote or model data."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Replay bundle directory does not exist: {root}")
    for name in ("quotes.csv", "forecasts.csv", "config.json", "manifest.json"):
        if not (root / name).is_file():
            raise ValueError(f"Replay bundle is missing {name}: {root}")
    manifest = _json_object(root / "manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported replay bundle schema_version; expected 1")
    if manifest.get("size_unit") != "shares":
        raise ValueError("Replay bundle size_unit must be 'shares'")
    mode = manifest.get("mode", "forecasts")
    if mode not in {"forecasts", "checkpoint"}:
        raise ValueError("Bundle mode must be 'forecasts' or 'checkpoint'")
    if mode == "checkpoint":
        for name in ("checkpoint.pt", "features.parquet"):
            if not (root / name).is_file():
                raise ValueError(f"Checkpoint bundle is missing {name}: {root}")
    _calibration_state(root, manifest)
    config = Config(**_json_object(root / "config.json"))
    return manifest, config


def load_bundle(directory, *, config_overrides=None, min_date=None):
    """Return validated quotes, model, configuration, and provenance.

    No implicit July cutoff is applied: the exported period is recorded in the
    manifest and may be March or April development data. A caller can provide
    an explicit local-session ``min_date`` filter.
    """
    root = Path(directory).expanduser().resolve()
    manifest, base_config = bundle_info(root)
    _verify_bundle_hashes(root, manifest)
    overrides = {} if config_overrides is None else dict(config_overrides)
    config = Config(**{**base_config.__dict__, **overrides})

    quote_header = pd.read_csv(root / "quotes.csv", nrows=0).columns.tolist()
    if set(quote_header) != set(COLS):
        raise ValueError("Bundle quotes.csv must contain only the six normalized quote columns")
    forecast_header = pd.read_csv(root / "forecasts.csv", nrows=0).columns.tolist()
    if set(forecast_header) != {"timestamp", "symbol", "prediction_bps", "available_at"}:
        raise ValueError("Bundle forecasts.csv must contain only forecast fields, without target labels")

    quotes = load_quotes(root / "quotes.csv", size_multiplier=1)
    if quotes.empty:
        raise ValueError("Bundle quotes.csv has no quotes")
    has_forecasts = not pd.read_csv(root / "forecasts.csv", nrows=1).empty
    tape = ForecastTape(root / "forecasts.csv") if has_forecasts else None
    tape_rows = {} if tape is None else tape.rows
    if not tape_rows and manifest.get("mode", "forecasts") == "forecasts":
        raise ValueError("Bundle forecasts.csv has no forecasts")
    quote_keys = set(zip(quotes.timestamp, quotes.symbol))
    unmatched = [key for key in tape_rows if key not in quote_keys]
    if unmatched:
        raise ValueError(f"{len(unmatched)} forecast endpoints have no matching quote; first: {unmatched[0]}")
    for (timestamp, _symbol), (_prediction, available_at) in tape_rows.items():
        if available_at != timestamp:
            raise ValueError("This replay bundle requires available_at == timestamp; use execution latency in config.json")
        if (int(timestamp.timestamp()) - config.decision_phase_s) % config.decision_s:
            raise ValueError("Forecast endpoints do not align with decision_s / decision_phase_s")
    if min_date is not None:
        cutoff = pd.Timestamp(min_date).date()
        dates = quotes.timestamp.dt.tz_convert("America/New_York").dt.date
        quotes = quotes.loc[dates >= cutoff].reset_index(drop=True)
        if quotes.empty:
            raise ValueError("No bundle quotes remain after the explicit minimum-date filter")
        if manifest.get("mode", "forecasts") == "forecasts":
            remaining = set(zip(quotes.timestamp, quotes.symbol))
            if not any(key in remaining for key in tape_rows):
                raise ValueError("No bundle forecasts remain after the explicit minimum-date filter")
    if manifest.get("mode", "forecasts") == "checkpoint":
        from .v10_model import V10CheckpointModel
        calibration = root / "calibration.json"
        model = V10CheckpointModel(root / "checkpoint.pt", root / "features.parquet",
                                   calibration_path=calibration if calibration.exists() else None)
    else:
        model = tape
    model.name = str(manifest.get("model_name", model.name))
    return ReplayBundle(quotes, model, config, manifest)
