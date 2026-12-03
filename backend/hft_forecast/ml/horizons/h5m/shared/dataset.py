"""Minute features joined to separately audited fine-grid labels, one stock at a time."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hft_forecast.core.calendar import TradingCalendar
from hft_forecast.data.manifest import Manifest
from hft_forecast.ml.base import LABEL_VALID
from hft_forecast.ml.datasets import with_session_columns
from hft_forecast.ml.features.registry import FEATURE_SETS, feature_columns
from hft_forecast.ml.horizons.h5m.shared.config import BenchmarkConfig
from hft_forecast.ml.horizons.h5m.shared.labels import averaged_labels
from hft_forecast.ml.horizons.h5m.signal_decay import utc_frame


def source_files(source: Path) -> list[Path]:
    """Resolve a curated Parquet directory/file or native TAQ manifest."""
    if source.suffix in {".yaml", ".yml"}:
        manifest = Manifest.model_validate(yaml.safe_load(source.read_text()))
        files = sorted({Path(e.path) for e in manifest.entries if e.dataset == "taq_nbbo_bars"})
    elif source.is_dir():
        files = sorted(source.rglob("*.parquet"))
    else:
        files = [source] if source.suffix == ".parquet" else []
    if not files or any(not p.is_file() for p in files):
        raise ValueError(f"No complete local quote source at {source}")
    return files


def load_stock(source: Path, symbol: str, config: BenchmarkConfig, grid: str) -> pl.DataFrame:
    """Slice manifest partitions to their dates before concatenation; never silently deduplicate."""
    day = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()
    if source.suffix in {".yaml", ".yml"}:
        manifest = Manifest.model_validate(yaml.safe_load(source.read_text()))
        if manifest.frequency != grid:
            raise ValueError(f"Manifest needs frequency={grid}, got {manifest.frequency}")
        entries = [
            e for e in manifest.entries if e.instrument == symbol and e.dataset == "taq_nbbo_bars"
        ]
        if not entries:
            raise ValueError(f"Missing {symbol} in {source}")
        parts = [
            pl.scan_parquet(e.path).filter(
                day.is_between(
                    max(config.start, date.fromisoformat(e.start)),
                    min(config.end, date.fromisoformat(e.end)),
                )
            )
            for e in entries
        ]
        scan = pl.concat(parts, how="diagonal_relaxed")
    else:
        per_stock = source / f"{symbol}.parquet"
        files = [per_stock] if source.is_dir() and per_stock.exists() else source_files(source)
        # TAQ daily exports can differ in integer widths and optional columns. Promote
        # compatible types without shortening windows or substituting missing prices.
        scan = pl.concat([pl.scan_parquet(path) for path in files], how="diagonal_relaxed")
    frame = scan.filter(
        (pl.col("instrument_id") == symbol) & day.is_between(config.start, config.end)
    ).collect()
    if frame.is_empty():
        raise ValueError(f"No {grid} data for {symbol} in configured dates")
    return utc_frame(frame).sort("timestamp")


def session_grid(
    frame: pl.DataFrame, seconds: int, calendar: TradingCalendar
) -> list[dict[str, Any]]:
    """Check the actual exchange-open grid, including DST and half-day closes."""
    rows = []
    date_column = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()
    for (day,), part in frame.with_columns(date_column.alias("_date")).group_by("_date"):
        start, close = calendar.session_bounds(day)
        expected = np.arange(
            start + np.timedelta64(seconds, "s"),
            close + np.timedelta64(seconds, "s"),
            np.timedelta64(seconds, "s"),
        )
        actual = part["timestamp"].sort().to_numpy().astype("datetime64[us]")
        skipped = int(np.searchsorted(expected, actual[0]))
        # Native TAQ omits the opening buckets before the first valid quote. It
        # builds the remaining grid through the close using same-session quotes.
        valid_suffix = np.array_equal(actual, expected[skipped:])
        rows.append(
            {
                "date": str(day),
                "rows": len(actual),
                "expected_rows": len(expected),
                "complete_grid": bool(np.array_equal(actual, expected)),
                "leading_missing_bars": skipped if valid_suffix else None,
            }
        )
    return rows


def audit_stock(
    source: Path,
    symbol: str,
    config: BenchmarkConfig,
    grid: str,
    calendar: TradingCalendar,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return data and source coverage without reducing the requested universe or dates."""
    frame = load_stock(source, symbol, config, grid)
    expected = {str(d) for d in calendar.sessions(config.start, config.end)}
    report = session_grid(frame, 5 if grid == "5s" else 60, calendar)
    observed = {str(row["date"]) for row in report}
    info = {
        "instrument_id": symbol,
        "grid": grid,
        "sessions": len(observed),
        "expected_sessions": len(expected),
        "missing_dates": sorted(expected - observed),
        "incomplete_grid_dates": sorted(
            row["date"] for row in report if row["leading_missing_bars"] is None
        ),
        "leading_gaps": {
            row["date"]: row["leading_missing_bars"]
            for row in report
            if row["leading_missing_bars"]
        },
        "has_label_price": config.label_price in frame.columns,
        "finite_label_price_rows": int(frame[config.label_price].is_finite().fill_null(False).sum())
        if config.label_price in frame.columns
        else 0,
        "rows": frame.height,
    }
    return frame, info


def check_data(
    minutes: Path, fine: Path, config: BenchmarkConfig, out: Path
) -> list[dict[str, Any]]:
    """Audit all requested names even when some files, sessions or TWAP columns are missing."""
    calendar = TradingCalendar()
    rows = []
    for symbol in config.instruments:
        for source, grid in ((minutes, "1min"), (fine, "5s")):
            try:
                _, info = audit_stock(source, symbol, config, grid, calendar)
                rows.append(info)
            except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
                rows.append({"instrument_id": symbol, "grid": grid, "error": str(exc)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "purpose": config.purpose,
                "requested_names": len(config.instruments),
                "start": str(config.start),
                "end": str(config.end),
                "coverage": rows,
            },
            indent=2,
        )
        + "\n"
    )
    return rows


def build_dataset(minutes: Path, fine: Path, config: BenchmarkConfig, out: Path) -> None:
    """Build a new immutable dataset, with full provenance and explicit partial-run status."""
    if out.exists():
        raise ValueError("Preserve previous datasets: choose a new output directory")
    out.mkdir(parents=True)
    calendar = TradingCalendar()
    sets = [FEATURE_SETS.get(ref.name).create(ref.params) for ref in config.features]
    coverage = []
    try:
        for symbol in config.instruments:
            minute, a = audit_stock(minutes, symbol, config, "1min", calendar)
            quotes, b = audit_stock(fine, symbol, config, "5s", calendar)
            coverage.extend([a, b])
            if config.purpose == "benchmark" and any(
                record["missing_dates"] or record["incomplete_grid_dates"] for record in (a, b)
            ):
                raise ValueError(
                    f"{symbol}: full shared-year quote coverage required; see coverage.json"
                )
            frame = with_session_columns(minute, calendar)
            # Future average prices never replace the midpoint read by a feature set.
            for feature_set in sets:
                frame = feature_set.compute(frame)
            closes = (
                frame.select("session_id", "timestamp", "seconds_to_close")
                .with_columns(
                    (pl.col("timestamp") + pl.duration(seconds=pl.col("seconds_to_close"))).alias(
                        "session_close"
                    )
                )
                .select("timestamp", "session_close")
            )
            frame = frame.join(closes, on="timestamp", validate="1:1")
            # The same-source d=0 quote must agree before the two grids can be mixed.
            bridge = frame.select("timestamp", "instrument_id", "mid").join(
                quotes.select("timestamp", "instrument_id", pl.col("mid").alias("_fine_mid")),
                on=["timestamp", "instrument_id"],
                how="left",
                validate="1:1",
            )
            if bridge["_fine_mid"].null_count() or not np.allclose(
                bridge["mid"],
                bridge["_fine_mid"],
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError(f"{symbol}: minute/fine midpoint sources disagree")
            frame = averaged_labels(frame, quotes, config)
            if "spread_bps" not in frame.columns:
                raise ValueError("Minute quotes need full spread_bps")
            actual_spread = (frame["ask"] - frame["bid"]) / frame["mid"] * 1e4
            if not np.allclose(frame["spread_bps"], actual_spread, atol=1e-8, rtol=0):
                raise ValueError("Stored spread_bps is not the full quoted spread")
            coverage[-2]["valid_labels"] = int(frame[LABEL_VALID].sum())
            empty_days = (
                frame.group_by("session_id")
                .agg(pl.col(LABEL_VALID).sum().alias("valid"))
                .filter(pl.col("valid") == 0)
            )
            coverage[-2]["sessions_without_valid_labels"] = sorted(
                str(np.datetime64(int(day), "D")) for day in empty_days["session_id"]
            )
            if not coverage[-2]["valid_labels"]:
                raise ValueError(f"{symbol}: no valid averaged labels; see coverage.json")
            frame.with_columns(pl.col(feature_columns(frame)).cast(pl.Float32)).write_parquet(
                out / f"{symbol}.parquet"
            )
    finally:
        (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    files = sorted(set(source_files(minutes) + source_files(fine)))
    metadata = {
        "config": config.model_dump(mode="json"),
        "config_hash": config.fingerprint(),
        "dataset_hash": config.dataset_fingerprint(),
        "complete": True,
        "purpose": config.purpose,
        "label": "log mean(t+300,t+375] - log mean(t,t+75]",
        "label_price": config.label_price,
        "label_end_offset_seconds": config.label_extent_seconds,
        "source_hashes": [
            {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files
        ],
    }
    (out / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
