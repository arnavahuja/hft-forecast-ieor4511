"""Reproduce only the original lag1 model's independent return head on real H1 bars."""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime

# ruff: noqa: D103
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hft_forecast.core.calendar import TradingCalendar
from hft_forecast.ml.base import FWD_LOGRET, LABEL_END, LABEL_VALID, SESSION_ID
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.cv import split, uniqueness_weights
from hft_forecast.ml.datasets import design_matrix, usable_rows, with_session_columns
from hft_forecast.ml.features import FEATURE_SETS
from hft_forecast.ml.features.registry import feature_columns
from hft_forecast.ml.labels import make_labels

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config_taq_lag1.yaml"


def run(quote_dir: Path, config: Path, out: Path) -> None:
    started = time.monotonic()
    if out.exists():
        raise ValueError("Preserve existing forecast run")
    out.mkdir(parents=True)
    cfg = ExperimentConfig.load(config)
    cal = TradingCalendar()
    feature_sets = [FEATURE_SETS.get(ref.name).create(ref.params) for ref in cfg.features]
    parts = []
    source = []
    for i, symbol in enumerate(cfg.data.instruments):
        path = quote_dir / (symbol + ".parquet")
        raw = pl.read_parquet(path).sort("timestamp")
        frame = with_session_columns(raw, cal)
        for f in feature_sets:
            frame = f.compute(frame)
        frame = make_labels(frame, cfg.horizon, cfg.labels)
        names = feature_columns(frame)
        causal = (
            pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in names])
            & (pl.col("seconds_to_close") >= (cfg.labels.start_lag_bars + cfg.horizon.steps) * 60)
            & (pl.col("seconds_since_open") >= cfg.labels.warmup_seconds)
            & (pl.col("seconds_to_close") >= cfg.labels.cooldown_seconds)
        )
        frame = frame.with_columns(causal.alias("causal_test_eligible")).select(
            "timestamp",
            "instrument_id",
            SESSION_ID,
            LABEL_END,
            FWD_LOGRET,
            LABEL_VALID,
            "causal_test_eligible",
            *names,
        )
        parts.append(frame)
        source.append({"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if i % 10 == 0:
            print("FEATURES", i + 1, "/", len(cfg.data.instruments), flush=True)
    frame = pl.concat(parts).sort("instrument_id", "timestamp")
    train_frame = usable_rows(frame)
    x, names = design_matrix(train_frame)
    y = train_frame[FWD_LOGRET].to_numpy()
    weights = uniqueness_weights(train_frame)
    forecasts = []
    folds = []
    for fold in split(train_frame, cfg.cv, cfg.horizon, cfg.embargo_bars):
        test = frame.filter(
            pl.col(SESSION_ID).is_in(list(fold.test_sessions)) & pl.col("causal_test_eligible")
        )
        cutoff = train_frame.filter(pl.Series(fold.train))[LABEL_END].max()
        first_test = test["timestamp"].min()
        if not isinstance(cutoff, datetime) or not isinstance(first_test, datetime):
            raise ValueError("Training cutoff and first prediction must be datetimes")
        assert cutoff < first_test
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=1.0, random_state=cfg.seed + fold.index)),
            ]
        )
        model.fit(x[fold.train], y[fold.train], ridge__sample_weight=weights[fold.train])
        pred = model.predict(test.select(names).to_numpy())
        part = test.select(
            "timestamp",
            "instrument_id",
            SESSION_ID,
            pl.col(LABEL_VALID).alias("legacy_label_valid"),
        ).with_columns(
            pl.Series("y_hat_logret", pred),
            pl.lit(fold.index, dtype=pl.Int32).alias("fold"),
            pl.lit("ridge_return_head_reproduced@1.0.0").alias("model"),
            pl.lit(cutoff).cast(pl.Datetime("us", "UTC")).alias("training_label_end_max"),
        )
        forecasts.append(part)
        folds.append(
            {
                "fold": fold.index,
                "train_rows": fold.n_train,
                "test_rows": test.height,
                "train_sessions": 40,
                "test_sessions": len(fold.test_sessions),
                "training_label_end_max": str(cutoff),
                "first_test": str(test["timestamp"].min()),
                "last_test": str(test["timestamp"].max()),
                "extra_causal_test_rows": int((~test[LABEL_VALID]).sum()),
                "scaler_mean": model.named_steps["scale"].mean_.tolist(),
                "scaler_scale": model.named_steps["scale"].scale_.tolist(),
                "coefficient": model.named_steps["ridge"].coef_.tolist(),
                "intercept": float(model.named_steps["ridge"].intercept_),
            }
        )
        print(
            "FOLD",
            fold.index,
            "train",
            fold.n_train,
            "test",
            test.height,
            "added causal rows",
            folds[-1]["extra_causal_test_rows"],
            flush=True,
        )
    output = pl.concat(forecasts).sort("timestamp", "instrument_id")
    assert not output.select("timestamp", "instrument_id").is_duplicated().any()
    assert output["y_hat_logret"].is_finite().all()
    output.write_parquet(out / "predictions.parquet")
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "real_market_data": True,
        "original_run_predictions_available": False,
        "model": "independent Ridge return head of logit_ridge",
        "config": str(config),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "prediction_sha256": hashlib.sha256((out / "predictions.parquet").read_bytes()).hexdigest(),
        "feature_names": names,
        "alpha": 1.0,
        "classifier_fitted": False,
        "n_predictions": output.height,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "sklearn": sklearn.__version__,
        "folds": folds,
        "source_files": source,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "test_mask_note": (
            "Only causal features and known session clock; "
            "future stale-target validity does not select forecasts."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        "FORECASTS_COMPLETE",
        output.height,
        "rows",
        metadata["elapsed_seconds"],
        "seconds",
        flush=True,
    )


def main() -> None:
    """Reproduce the fixed Ridge head using authorized local one-minute quote bars."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.quotes, args.config, args.out)


if __name__ == "__main__":
    main()
