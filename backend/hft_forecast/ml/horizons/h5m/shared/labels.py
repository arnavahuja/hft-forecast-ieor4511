"""Exact forward midpoint averages; future values never enter feature columns."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from hft_forecast.ml.base import DIRECTION, FWD_LOGRET, LABEL_END, LABEL_VALID, MAGNITUDE_BPS
from hft_forecast.ml.horizons.h5m.shared.config import BenchmarkConfig
from hft_forecast.ml.horizons.h5m.signal_decay import utc_frame


def averaged_labels(
    decisions: pl.DataFrame, quotes: pl.DataFrame, config: BenchmarkConfig
) -> pl.DataFrame:
    """Join only exact quote endpoints in (t,t+75] and (t+300,t+375].

    Inputs may span instruments and sessions. The caller attaches each decision's actual
    exchange close. Timestamp matching rather than row shifting makes gaps explicit.
    Stale flags apply to every observation used by a window, not just its final quote.
    """
    decisions, quotes = utc_frame(decisions), utc_frame(quotes)
    required = {"timestamp", "instrument_id", "bid", "ask", config.label_price}
    if not required.issubset(quotes.columns):
        raise ValueError(
            f"Five-second quotes need {sorted(required)}; no snapshot/TWAP substitution"
        )
    if "session_close" not in decisions.columns:
        raise ValueError("Decisions need the actual exchange session_close")
    price = quotes[config.label_price].to_numpy().astype(float)
    bid, ask = quotes["bid"].to_numpy(), quotes["ask"].to_numpy()
    if not np.all(np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)):
        raise ValueError("Invalid NBBO bid/ask")
    if "mid" in quotes.columns and not np.allclose(
        quotes["mid"], (bid + ask) / 2, atol=1e-8, rtol=0
    ):
        raise ValueError("Snapshot midpoint disagrees with bid/ask")
    if np.any(np.isfinite(price) & (price <= 0)):
        raise ValueError("Nonpositive midpoint label price")
    if config.drop_stale_targets and "is_stale" not in quotes.columns:
        raise ValueError("Stale-target policy requires explicit is_stale flags")
    quote = quotes.select(
        "timestamp",
        "instrument_id",
        pl.col(config.label_price).alias("_price"),
        (pl.col("is_stale").cast(pl.Int8) if "is_stale" in quotes.columns else pl.lit(0)).alias(
            "_stale"
        ),
    )
    keys = decisions.select("timestamp", "instrument_id")
    parts = []
    offsets = range(
        config.label_grid_seconds, config.label_window_seconds + 1, config.label_grid_seconds
    )
    for side, shift in (("start", 0), ("end", config.horizon.seconds)):
        requests = pl.concat(
            [
                keys.with_columns(
                    (pl.col("timestamp") + timedelta(seconds=shift + offset)).alias("_quote_time")
                )
                for offset in offsets
            ]
        )
        found = requests.join(
            quote.rename({"timestamp": "_quote_time"}),
            on=["_quote_time", "instrument_id"],
            how="left",
            validate="m:1",
        )
        parts.append(
            found.group_by("timestamp", "instrument_id").agg(
                pl.col("_price").mean().alias(f"label_{side}_mid"),
                pl.col("_price").is_finite().fill_null(False).sum().alias(f"_{side}_count"),
                pl.col("_stale").fill_null(1).max().alias(f"_{side}_stale"),
            )
        )
    out = decisions
    for part in parts:
        out = out.join(part, on=["timestamp", "instrument_id"], how="left", validate="1:1")
    count = config.label_window_seconds // config.label_grid_seconds
    out = out.with_columns(
        (pl.col("timestamp") + timedelta(seconds=config.label_extent_seconds)).alias(LABEL_END),
        (pl.col("label_end_mid").log() - pl.col("label_start_mid").log()).alias(FWD_LOGRET),
    )
    valid = (
        (pl.col("_start_count") == count)
        & (pl.col("_end_count") == count)
        & (pl.col(LABEL_END) <= pl.col("session_close"))
        & (pl.col("seconds_since_open") >= config.warmup_seconds)
        & (pl.col("seconds_to_close") >= config.cooldown_seconds)
        & pl.col(FWD_LOGRET).is_finite()
    )
    if config.drop_stale_targets:
        valid = valid & (pl.col("_start_stale") == 0) & (pl.col("_end_stale") == 0)
    out = out.with_columns(valid.fill_null(False).alias(LABEL_VALID))
    out = out.with_columns(
        pl.when(pl.col(LABEL_VALID)).then(pl.col(FWD_LOGRET)).otherwise(None).alias(FWD_LOGRET),
    )
    return out.with_columns(
        pl.when(pl.col(FWD_LOGRET) * 1e4 > config.dead_zone_bps)
        .then(1)
        .when(pl.col(FWD_LOGRET) * 1e4 < -config.dead_zone_bps)
        .then(-1)
        .otherwise(0)
        .cast(pl.Int8)
        .alias(DIRECTION),
        (pl.col(FWD_LOGRET).abs() * 1e4).alias(MAGNITUDE_BPS),
    ).drop("_start_count", "_end_count", "_start_stale", "_end_stale")
