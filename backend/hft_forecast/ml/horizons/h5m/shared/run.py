"""Fold-local fitting and prediction on the common year, labels and minute features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hft_forecast.analytics.robustness.core import walk_forward_windows
from hft_forecast.ml.base import (
    DIRECTION,
    FWD_LOGRET,
    LABEL_END,
    LABEL_VALID,
    MAGNITUDE_BPS,
    SESSION_ID,
)
from hft_forecast.ml.cv import split, uniqueness_weights
from hft_forecast.ml.determinism import environment
from hft_forecast.ml.features.registry import feature_columns
from hft_forecast.ml.horizons.h5m.shared.config import BenchmarkConfig
from hft_forecast.ml.horizons.h5m.shared.metrics import evaluate
from hft_forecast.ml.models.registry import MODELS


def feature_eligible(frame: pl.DataFrame) -> pl.DataFrame:
    """Prediction eligibility must use features and the session clock, never future staleness."""
    return frame.filter(
        pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in feature_columns(frame)])
    )


def _predict_fold(
    block: pl.DataFrame,
    config: BenchmarkConfig,
    index: int,
    directory: Path,
    train_days: list[int],
    test_days: list[int],
) -> dict[str, Any]:
    """Fit every head on identical historical rows, with the actual 375s label end."""
    known = feature_eligible(block)
    train_rows = known.filter(pl.col(SESSION_ID).is_in(train_days) & pl.col(LABEL_VALID))
    test = known.filter(
        pl.col(SESSION_ID).is_in(test_days)
        & (pl.col(LABEL_END) <= pl.col("session_close"))
        & (pl.col("seconds_since_open") >= config.warmup_seconds)
        & (pl.col("seconds_to_close") >= config.cooldown_seconds)
    )
    if set(train_rows[SESSION_ID].unique().to_list()) != set(train_days):
        raise ValueError(f"Fold {index}: a scheduled training session has no usable labels")
    if set(test[SESSION_ID].unique().to_list()) != set(test_days):
        raise ValueError(f"Fold {index}: a scheduled test session has no causal features")

    # CV sees the scheduled test rows even when their ex-post labels are all invalid.
    # Removing those rows before split() can move the date boundary and suppress predictions.
    candidates = pl.concat([train_rows, test])
    embargo = (config.label_extent_seconds + 59) // 60
    fold = next(split(candidates, config.cv, config.horizon, embargo), None)
    if fold is None:
        raise ValueError("Fold has insufficient training labels; never silently skip a test period")
    train = candidates.filter(pl.Series(fold.train))
    cutoff, first = train[LABEL_END].max(), test["timestamp"].min()
    if (
        cutoff is None
        or first is None
        or not train.select((pl.col(LABEL_END) < pl.lit(first)).all()).item()
    ):
        raise ValueError("Training labels reach into prediction time")
    columns = feature_columns(train)
    # Respect the frozen float64 Forecaster contract; only one fold is materialized.
    x = train.select(columns).to_numpy().astype(np.float64, copy=False)
    xt = test.select(columns).to_numpy().astype(np.float64, copy=False)
    weights = uniqueness_weights(train)
    for ref in config.models:
        spec = MODELS.get(ref.name)
        model = spec.create(ref.params)
        model.set_feature_names(tuple(columns))
        model.fit(
            x,
            train[DIRECTION].to_numpy().astype(np.int64),
            train[FWD_LOGRET].to_numpy(),
            weights if model.supports_sample_weight else None,
            config.seed + index,
        )
        probabilities, returns = model.predict(xt)
        if not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(returns)):
            raise ValueError(f"{ref.name} produced nonfinite predictions")
        part = test.select(
            "timestamp",
            "instrument_id",
            SESSION_ID,
            "seconds_since_open",
            "spread_bps",
            FWD_LOGRET,
            DIRECTION,
            MAGNITUDE_BPS,
            LABEL_END,
            LABEL_VALID,
        ).with_columns(
            pl.lit(index).alias("fold"),
            pl.lit(spec.label).alias("model"),
            pl.Series("p_down", probabilities[:, 0]),
            pl.Series("p_flat", probabilities[:, 1]),
            pl.Series("p_up", probabilities[:, 2]),
            pl.Series("y_hat_logret", returns),
            pl.lit(cutoff).alias("training_label_end_max"),
            pl.lit(config.protocol).alias("protocol"),
            pl.lit(config.forecast_fingerprint()).alias("benchmark_config_hash"),
        )
        part.write_parquet(directory / f"fold_{index:03d}_{ref.name}.parquet")
    return {
        "fold": index,
        "train_rows": train.height,
        "prediction_rows_per_model": test.height,
        "scorable_rows_per_model": int(test[LABEL_VALID].sum()),
        "train_sessions": len(fold.train_sessions),
        "test_sessions": len(fold.test_sessions),
        "training_label_end_max": str(cutoff),
        "first_test": str(first),
        "last_test": str(test["timestamp"].max()),
    }


def score(predictions: Path, config: BenchmarkConfig, out: Path) -> None:
    """Score saved new-protocol predictions without rebuilding or reinterpreting labels."""
    scan = pl.scan_parquet(predictions)
    hashes = scan.select("benchmark_config_hash").unique().collect()["benchmark_config_hash"]
    if hashes.to_list() != [config.forecast_fingerprint()]:
        raise ValueError("Predictions were not made with this exact benchmark configuration")
    # Eligibility for scoring can inspect labels; causal predictions are saved beforehand.
    frame = scan.filter(
        pl.col(LABEL_VALID)
        & ((pl.col("seconds_since_open").cast(pl.Int64) % config.horizon.seconds) == 0)
    ).collect()
    metrics, daily = evaluate(frame, config)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "shared_metrics.csv").exists():
        raise ValueError("Preserve scored cost scenarios: choose a new report directory")
    metrics.write_csv(out / "shared_metrics.csv")
    daily.write_csv(out / "daily_ic.csv")
    print(metrics)


def train(dataset: Path, config: BenchmarkConfig, out: Path) -> None:
    """Read at most one 40/10-session fold rather than a year of fine quotes or tensors."""
    with_costs = config.costs.fees_bps is not None or config.costs.taxes_bps is not None
    if with_costs:
        config.costs.additional_bps()
    metadata = json.loads((dataset / "dataset.json").read_text())
    if not metadata.get("complete") or metadata["dataset_hash"] != config.dataset_fingerprint():
        raise ValueError("Dataset is incomplete or belongs to another protocol/config")
    files = [dataset / f"{s}.parquet" for s in config.instruments]
    if any(not p.exists() for p in files):
        raise ValueError("A required stock is absent; do not silently reduce the shared universe")
    if out.exists():
        raise ValueError("Choose a new run directory; preserve all trials")
    out.mkdir(parents=True)
    folds_dir = out / "folds"
    folds_dir.mkdir()
    scan = pl.scan_parquet(files)
    sessions = scan.select(SESSION_ID).unique().sort(SESSION_ID).collect()[SESSION_ID].to_list()
    windows = walk_forward_windows(
        len(sessions), config.cv.train_sessions, config.cv.test_sessions, config.cv.anchored
    )
    if not windows:
        raise ValueError("Insufficient sessions for the requested walk-forward schedule")
    records = []
    for index, window in enumerate(windows):
        days = sessions[window.train_start : window.test_end]
        block = (
            scan.filter(pl.col(SESSION_ID).is_in(days)).collect().sort("instrument_id", "timestamp")
        )
        split_at = window.train_end - window.train_start
        records.append(
            _predict_fold(block, config, index, folds_dir, days[:split_at], days[split_at:])
        )
        print(f"Fold {index}: {records[-1]['train_rows']} train rows", flush=True)
    pl.scan_parquet(sorted(folds_dir.glob("*.parquet"))).sink_parquet(out / "predictions.parquet")
    (out / "config.json").write_text(json.dumps(config.model_dump(mode="json"), indent=2) + "\n")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "config_hash": config.fingerprint(),
                "protocol": config.protocol,
                "purpose": config.purpose,
                "folds": records,
                "environment": environment(config.seed),
                "label_end_seconds": config.label_extent_seconds,
                "metric_sampling_seconds": config.horizon.seconds,
                "coverage_ratio_is_execution": False,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    if with_costs:
        score(out / "predictions.parquet", config, out)
    else:
        print("Forecasts saved. Supply round-trip fees and taxes to generate shared metrics.")
