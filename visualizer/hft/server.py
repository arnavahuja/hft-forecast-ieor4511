import asyncio
import json
import math
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .bundle import bundle_info, load_bundle
from .data import load_quotes, synthetic
from .engine import Engine, Config
from .models import make_model


app = FastAPI(title="Occudo market replay")
ROOT = Path(__file__).resolve().parents[1]


class _DerivedRawReplay:
    """Invert a verified nonzero scalar on a validated tape, only in memory."""

    def __init__(self, supplied, alpha):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Raw comparison requires a finite positive calibration alpha")
        for value, _available in supplied.rows.values():
            if not math.isfinite(value / alpha):
                raise ValueError("Raw comparison would produce a nonfinite forecast")
        self.supplied = supplied
        self.alpha = alpha
        self.name = f"Derived raw comparison / {supplied.name}"

    def predict(self, symbol, history):
        value = self.supplied.predict(symbol, history)
        if value is None:
            return None
        result = value / self.alpha
        if not math.isfinite(result):
            raise ValueError("Raw comparison produced a nonfinite forecast")
        return result


def _calibration_alpha(directory, manifest):
    # Called only after bundle_info/load_bundle validates calibration.json.
    if "calibration_alpha" in manifest:
        return float(manifest["calibration_alpha"])
    calibration = json.loads((Path(directory) / "calibration.json").read_text(encoding="utf-8"))
    return float(calibration["alpha"])


def _raw_availability(directory=None, manifest=None):
    if directory is None or manifest is None:
        return False, "Raw comparison requires a calibrated saved-forecast HFT_BUNDLE."
    if manifest.get("mode", "forecasts") != "forecasts":
        return False, "Raw comparison supports saved forecasts only, not checkpoint mode."
    if not manifest.get("calibrated", False):
        return False, "The supplied bundle is already raw; no derived comparison is needed."
    alpha = _calibration_alpha(directory, manifest)
    if not math.isfinite(alpha) or alpha <= 0:
        return False, "Raw comparison is unavailable: calibration alpha must be finite and positive; zero-scaled forecasts cannot be inverted."
    return True, None


def _variant_options(directory=None, manifest=None):
    enabled, reason = _raw_availability(directory, manifest)
    raw = {"value": "derived_raw", "label": "Raw comparison (derived)", "enabled": enabled}
    if reason:
        raw["reason"] = reason
    return [{"value": "supplied", "label": "Supplied model", "enabled": True}, raw]


def _mode_label(manifest, replay_variant="supplied"):
    if replay_variant == "derived_raw":
        return "Derived raw comparison · saved forecasts"
    if manifest:
        if manifest.get("mode", "forecasts") == "checkpoint":
            return "Supplied model · checkpoint inference with precomputed features"
        return "Supplied model · saved forecasts"
    return "Supplied model · configured model" if os.getenv("HFT_DATA") else "Supplied model · synthetic demonstration"


def _raw_metadata(manifest, alpha):
    runtime = dict(manifest)
    warnings = list(manifest.get("warnings", []))
    warnings.append(
        "Derived raw comparison divides exported forecasts by the verified frozen March alpha in memory. "
        "No checkpoint inference is performed, and reconstructed values are not verified original raw predictions."
    )
    if not any("future" in warning.lower() and "target" in warning.lower() for warning in warnings):
        warnings.append("Saved forecasts retain the original future-valid target selection; raw reconstruction does not remove that endpoint-selection limitation.")
    if not any("development" in warning.lower() for warning in warnings):
        warnings.append("March and April are development periods; this is not an untouched evaluation or proof of profitability.")
    runtime["warnings"] = warnings
    runtime["replay_comparison"] = {
        "variant": "derived_raw", "method": "exported_prediction_bps / frozen_alpha",
        "alpha": alpha, "checkpoint_inference": False,
    }
    return runtime


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/info")
def info():
    if os.getenv("HFT_BUNDLE"):
        try:
            manifest, config = bundle_info(os.environ["HFT_BUNDLE"])
            return {"source": manifest.get("source", "V10 historical forecast replay"),
                    "model": manifest.get("model_name", "V10 replay"),
                    "minimum_date": os.getenv("HFT_MIN_DATE"),
                    "config": config.__dict__, "warnings": manifest.get("warnings", []),
                    "evaluation_role": manifest.get("evaluation_role"), "manifest": manifest,
                    "replay_variants": _variant_options(os.environ["HFT_BUNDLE"], manifest),
                    "replay_variant": "supplied", "replay_mode_label": _mode_label(manifest)}
        except (ValueError, OSError) as error:
            return JSONResponse({"error": str(error)}, status_code=400)
    return {"source": os.getenv("HFT_DATA", "SYNTHETIC — not market evidence"),
            "model": os.getenv("HFT_MODEL", "momentum"),
            "minimum_date": os.getenv("HFT_MIN_DATE", "2024-07-01"),
            "config": Config().__dict__, "warnings": [],
            "replay_variants": _variant_options(), "replay_variant": "supplied",
            "replay_mode_label": _mode_label({})}


def _prepare_replay(overrides, replay_variant="supplied"):
    """All input loading happens in a worker thread, outside the socket loop."""
    if not isinstance(replay_variant, str) or replay_variant not in {"supplied", "derived_raw"}:
        raise ValueError("replay_variant must be supplied or derived_raw")
    if os.getenv("HFT_BUNDLE"):
        if os.getenv("HFT_DATA") or os.getenv("HFT_MODEL") or os.getenv("HFT_SIZE_MULTIPLIER"):
            raise ValueError("Use HFT_BUNDLE alone; unset HFT_DATA, HFT_MODEL and HFT_SIZE_MULTIPLIER")
        if replay_variant == "derived_raw":
            manifest, _ = bundle_info(os.environ["HFT_BUNDLE"])
            available, reason = _raw_availability(os.environ["HFT_BUNDLE"], manifest)
            if not available:
                raise ValueError(reason)
        bundle = load_bundle(os.environ["HFT_BUNDLE"], config_overrides=overrides,
                             min_date=os.getenv("HFT_MIN_DATE"))
        if replay_variant == "derived_raw":
            # The loader verifies all declared hashes before any division/model wrapping.
            alpha = _calibration_alpha(os.environ["HFT_BUNDLE"], bundle.manifest)
            model = _DerivedRawReplay(bundle.model, alpha)
            return bundle.quotes, model, bundle.config, _raw_metadata(bundle.manifest, alpha)
        return bundle.quotes, bundle.model, bundle.config, bundle.manifest
    if replay_variant == "derived_raw":
        raise ValueError(_raw_availability()[1])
    data = load_quotes(os.environ["HFT_DATA"], size_multiplier=int(os.getenv("HFT_SIZE_MULTIPLIER", "1"))) if os.getenv("HFT_DATA") else synthetic()
    dates = data.timestamp.dt.tz_convert("America/New_York").dt.date
    data = data[dates >= pd.Timestamp(os.getenv("HFT_MIN_DATE", "2024-07-01")).date()]
    if data.empty:
        raise ValueError("No quotes in replay period")
    return data, make_model(os.getenv("HFT_MODEL", "momentum")), Config(**overrides), {}


@app.websocket("/replay")
async def replay(ws: WebSocket):
    await ws.accept()
    try:
        args = await ws.receive_json()
        if not isinstance(args, dict):
            raise ValueError("Replay settings must be a JSON object")
        replay_variant = args.pop("replay_variant", "supplied")
        requested_speed = float(args.pop("speed", 120))
        if not math.isfinite(requested_speed):
            raise ValueError("Replay speed must be finite")
        speed = min(10000, max(1, requested_speed))
        data, model, config, manifest = await asyncio.to_thread(_prepare_replay, args, replay_variant)
        engine = Engine(model, config)
        previous = None
        mode_label = _mode_label(manifest, replay_variant)
        source = manifest.get("source", os.getenv("HFT_DATA", "SYNTHETIC — not market evidence"))
        await ws.send_json({"type": "start", "symbols": sorted(data.symbol.unique().tolist()),
                            "model": model.name, "config": config.__dict__,
                            "source": source, "replay_variant": replay_variant,
                            "replay_mode_label": mode_label, "manifest": manifest,
                            "evaluation_role": manifest.get("evaluation_role"),
                            "warnings": manifest.get("warnings", [])})
        for tick in engine.replay(data):
            timestamp = pd.Timestamp(tick["timestamp"])
            if previous is not None:
                await asyncio.sleep(min(.5, (timestamp - previous).total_seconds() / speed))
            previous = timestamp
            await ws.send_json(tick)
        await ws.send_json({"type": "end", "summary": engine.summary(), "model": model.name,
                            "source": source, "replay_variant": replay_variant,
                            "replay_mode_label": mode_label})
    except WebSocketDisconnect:
        pass
    except Exception as error:
        try:
            await ws.send_json({"type": "error", "message": str(error)})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass
