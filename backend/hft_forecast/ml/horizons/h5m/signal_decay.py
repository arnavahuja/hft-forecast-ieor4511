"""Fixed minute-decision scores against five-minute labels on a five-second quote grid.

This research entry point never fits a model and never connects to WRDS. Run with
``python -m hft_forecast.ml.horizons.h5m.signal_decay --help``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hft_forecast.core.calendar import TradingCalendar

KEYS = ["timestamp", "instrument_id"]
DEFAULT_DELAYS = (0, 5, 10, 15, 20, 30, 45, 60, 90, 120)
METRICS = ("pearson_ic", "rank_ic")


@dataclass(frozen=True)
class Settings:
    """Pre-specified evaluation settings, recorded verbatim in the output manifest."""

    delays: tuple[int, ...] = DEFAULT_DELAYS
    hold_seconds: int = 300
    min_stocks: int = 5
    bootstrap_samples: int = 2000
    block_days: int = 5
    seed: int = 42
    exclude_stale: bool = False

    def __post_init__(self) -> None:
        if not self.delays or tuple(sorted(set(self.delays))) != self.delays:
            raise ValueError("Delays must be nonempty, unique and increasing")
        if self.delays[0] != 0 or any(d < 0 or d % 5 for d in self.delays):
            raise ValueError("Include delay 0; every delay must be a nonnegative multiple of 5s")
        if self.hold_seconds <= 0 or self.hold_seconds % 5:
            raise ValueError("Holding horizon must be a positive multiple of 5s")
        if self.min_stocks < 3 or self.bootstrap_samples < 100 or self.block_days < 1:
            raise ValueError("Need >=3 stocks, >=100 bootstrap draws and >=1 block day")


def utc_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """Use canonical UTC microsecond timestamps; naive canonical times are assumed UTC."""
    if not all(k in frame.columns for k in KEYS):
        raise ValueError(f"Missing canonical keys {KEYS}")
    dtype = frame.schema["timestamp"]
    if not isinstance(dtype, pl.Datetime):
        raise ValueError("timestamp must be a Parquet Datetime column, not a date/string")
    ts = pl.col("timestamp").dt.cast_time_unit("us")
    ts = (
        ts.dt.replace_time_zone("UTC")
        if dtype.time_zone is None
        else ts.dt.convert_time_zone("UTC")
    )
    out = frame.with_columns(ts, pl.col("instrument_id").cast(pl.String))
    if out.select(pl.any_horizontal(pl.col(KEYS).is_null()).any()).item():
        raise ValueError("Null timestamp/instrument key")
    if out.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicate timestamp/instrument keys; resolve overlapping cache versions")
    return out.sort(KEYS)


def normalize_scores(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Freeze provided scores, without recomputing or scaling them on the fine grid."""
    frame = utc_frame(frame)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing score columns: {sorted(missing)}")
    if any(c in KEYS or c.startswith("_") for c in columns) or len(set(columns)) != len(columns):
        raise ValueError("Score names must be unique non-key names without a leading underscore")
    if ((frame["timestamp"].dt.epoch("us") % 60_000_000) != 0).any():
        raise ValueError("Keep original minute decisions: score timestamps must be on minute ends")
    anchor = (
        [pl.col("decision_mid").cast(pl.Float64)]
        if "decision_mid" in frame.columns and "decision_mid" not in columns
        else []
    )
    return frame.select(*KEYS, *[pl.col(c).cast(pl.Float64) for c in columns], *anchor)


def normalize_bars(frame: pl.DataFrame, exclude_stale: bool = False) -> pl.DataFrame:
    """Derive the target exclusively from bid/ask and audit the declared five-second grid."""
    frame = utc_frame(frame)
    if not {"bid", "ask"} <= set(frame.columns):
        raise ValueError("Five-second bars need bid and ask; trade close/VWAP is not a target")
    if ((frame["timestamp"].dt.epoch("us") % 5_000_000) != 0).any():
        raise ValueError("Quote timestamps must lie on the 5s bar-end grid")
    diffs = (
        frame.sort(["instrument_id", "timestamp"])
        .select(pl.col("timestamp").diff().over("instrument_id").dt.total_seconds())
        .to_series()
        .drop_nulls()
    )
    positive = diffs.filter(diffs > 0)
    if len(positive) and positive.min() != 5:
        raise ValueError("Input does not demonstrate a 5s grid; do not interpolate 1min bars")
    valid = (
        pl.col("bid").is_finite()
        & pl.col("ask").is_finite()
        & (pl.col("bid") > 0)
        & (pl.col("ask") > pl.col("bid"))
    )
    mid = (pl.col("bid") + pl.col("ask")) / 2
    if "mid" in frame.columns:
        mismatch = frame.select(
            (valid & pl.col("mid").is_finite() & ((pl.col("mid") - mid).abs() > 1e-8)).any()
        ).item()
        if mismatch:
            raise ValueError("Stored mid disagrees with (bid+ask)/2")
    if exclude_stale and "is_stale" not in frame.columns:
        raise ValueError("--exclude-stale needs an is_stale column")
    stale = (
        pl.col("is_stale").cast(pl.Boolean)
        if "is_stale" in frame.columns
        else pl.lit(None, pl.Boolean)
    )
    return frame.select(
        *KEYS, pl.when(valid).then(mid).otherwise(None).alias("_mid"), stale.alias("_stale")
    )


def align_labels(
    scores: pl.DataFrame, bars: pl.DataFrame, columns: list[str], settings: Settings
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Exact endpoint joins preserve seconds through missing rows; no forward/back fill."""
    joined = scores
    finite_scores = pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in columns])
    valid_names = []
    for delay in settings.delays:
        for endpoint, offset in (("entry", delay), ("exit", delay + settings.hold_seconds)):
            lookup = bars.select(
                (pl.col("timestamp") - pl.duration(seconds=offset)).alias("timestamp"),
                "instrument_id",
                pl.col("_mid").alias(f"_{endpoint}_{delay}"),
                pl.col("_stale").alias(f"_{endpoint}_stale_{delay}"),
            )
            joined = joined.join(lookup, on=KEYS, how="left", validate="1:1")
        valid = (
            pl.col(f"_entry_{delay}").is_finite() & pl.col(f"_exit_{delay}").is_finite()
        ).fill_null(False)
        if settings.exclude_stale:
            valid = valid & ~pl.col(f"_entry_stale_{delay}").fill_null(True)
            valid = valid & ~pl.col(f"_exit_stale_{delay}").fill_null(True)
        name = f"_valid_{delay}"
        joined = joined.with_columns(
            valid.alias(name),
            (pl.col(f"_exit_{delay}").log() - pl.col(f"_entry_{delay}").log()).alias(
                f"_return_{delay}"
            ),
        )
        valid_names.append(name)
    common = pl.all_horizontal([pl.col(c) for c in valid_names]) & finite_scores
    coverage = []
    common_count = joined.filter(common).height
    anchor_stats: dict[str, Any] = {}
    if "decision_mid" in joined.columns:
        anchor = joined.filter(
            finite_scores
            & pl.col("_entry_0").is_finite()
            & pl.col("decision_mid").is_finite()
            & (pl.col("decision_mid") > 0)
        ).select(((pl.col("_entry_0") / pl.col("decision_mid") - 1) * 1e4).abs())
        gap = anchor.to_series()
        anchor_stats = {
            "decision_mid_compared_rows": len(gap),
            "decision_mid_gap_max_abs_bps": gap.max(),
            "decision_mid_gap_gt_0_01bps_rows": int((gap > 0.01).sum()),
        }
    for delay in settings.delays:
        available = joined.filter(finite_scores & pl.col(f"_valid_{delay}"))
        stale = available.select(
            (pl.col(f"_entry_stale_{delay}") | pl.col(f"_exit_stale_{delay}")).mean()
        ).item()
        coverage.append(
            {
                "delay_seconds": delay,
                "candidate_rows": joined.height,
                "finite_score_rows": joined.filter(finite_scores).height,
                "available_endpoint_rows": available.height,
                "common_endpoint_rows": common_count,
                "stale_endpoint_share": stale,
                **anchor_stats,
            }
        )
    return joined.filter(common), coverage


def minute_correlations(
    aligned: pl.DataFrame, columns: list[str], settings: Settings
) -> pl.DataFrame:
    """Same stocks and same defined-correlation minutes across all scores and delays."""
    expressions = [pl.len().alias("n_stocks")]
    for i, column in enumerate(columns):
        for delay in settings.delays:
            expressions.extend(
                [
                    pl.corr(column, f"_return_{delay}").alias(f"p_{i}_{delay}"),
                    pl.corr(column, f"_return_{delay}", method="spearman").alias(f"r_{i}_{delay}"),
                ]
            )
    wide = aligned.group_by("timestamp").agg(expressions)
    names = [c for c in wide.columns if c.startswith(("p_", "r_"))]
    wide = wide.filter(
        (pl.col("n_stocks") >= settings.min_stocks)
        & pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in names])
    )
    parts = []
    for i, column in enumerate(columns):
        for delay in settings.delays:
            parts.append(
                wide.select(
                    "timestamp",
                    "n_stocks",
                    pl.lit(column).alias("score"),
                    pl.lit(delay).alias("delay_seconds"),
                    pl.col(f"p_{i}_{delay}").alias("pearson_ic"),
                    pl.col(f"r_{i}_{delay}").alias("rank_ic"),
                )
            )
    return pl.concat(parts).sort(["timestamp", "score", "delay_seconds"])


def bootstrap_indices(n: int, draws: int, block_days: int, seed: int) -> np.ndarray:
    """Circular moving-day-block bootstrap, using identical draws for every curve."""
    block = min(n, block_days)
    starts = np.random.default_rng(seed).integers(0, n, size=(draws, (n + block - 1) // block))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def summarize(daily: pl.DataFrame, settings: Settings) -> pl.DataFrame:
    """Day-weighted means, paired changes and pointwise/simultaneous bootstrap intervals."""
    days = daily["date"].n_unique()
    indices = bootstrap_indices(
        days, settings.bootstrap_samples, settings.block_days, settings.seed
    )
    rows = []
    for score in sorted(daily["score"].unique().to_list()):
        subset = daily.filter(pl.col("score") == score)
        for metric in METRICS:
            values = np.column_stack(
                [
                    subset.filter(pl.col("delay_seconds") == d).sort("date")[metric].to_numpy()
                    for d in settings.delays
                ]
            )
            if values.shape[0] != days or not np.isfinite(values).all():
                raise ValueError("Daily comparison support must match across all delays")
            estimate = values.mean(axis=0)
            if days < 2:
                lo = hi = delta_lo = delta_hi = np.full(len(settings.delays), np.nan)
                radius = float("nan")
            else:
                draws = values[indices].mean(axis=1)
                lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
                delta_lo, delta_hi = np.quantile(draws - draws[:, [0]], [0.025, 0.975], axis=0)
                radius = float(np.quantile(np.max(np.abs(draws - estimate), axis=1), 0.95))
            for j, delay in enumerate(settings.delays):
                rows.append(
                    {
                        "score": score,
                        "metric": metric,
                        "delay_seconds": delay,
                        "hold_seconds": settings.hold_seconds,
                        "ic": estimate[j],
                        "ci_low": lo[j],
                        "ci_high": hi[j],
                        "simultaneous_low": estimate[j] - radius,
                        "simultaneous_high": estimate[j] + radius,
                        "delta_vs_d0": estimate[j] - estimate[0],
                        "delta_ci_low": delta_lo[j],
                        "delta_ci_high": delta_hi[j],
                        "n_days": days,
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col(pl.Float64).fill_nan(None))


def parquet_files(paths: list[Path]) -> list[Path]:
    """Resolve curated Parquet files/directories, never silently deduplicating observations."""
    files: set[Path] = set()
    for path in paths:
        if not path.exists():
            raise ValueError(f"Input not found: {path}")
        files.update(p.resolve() for p in (path.rglob("*.parquet") if path.is_dir() else [path]))
    if not files:
        raise ValueError("No Parquet files found")
    return sorted(files)


def cache_files(root: Path, frequency: str = "5s") -> list[Path]:
    """Read one latest cumulative TAQ quote cache version per instrument, like h5m."""
    cache = root / "cache" if (root / "cache").is_dir() else root
    found = {}
    for path in sorted(cache.glob("*/meta.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        req = meta.get("request", {})
        if (
            req.get("source") != "wrds_taq"
            or req.get("dataset") != "taq_nbbo_bars"
            or meta.get("frequency", req.get("frequency")) != frequency
        ):
            continue
        versions = meta.get("versions", [])
        if not versions:
            continue
        instruments = tuple(req.get("instruments", []))
        if len(instruments) != 1 or instruments[0] in found:
            raise ValueError("Ambiguous/multi-stock cache; pass a curated --bars-5s directory")
        found[instruments[0]] = path.parent / versions[-1]["file"]
    if not found:
        raise ValueError(f"No {frequency} TAQ quote cache under {root}; 1min bars are insufficient")
    return parquet_files(list(found.values()))


def feature_scores(
    config_path: Path,
    data_dir: Path,
    requested: list[str] | None = None,
) -> tuple[pl.DataFrame, list[Path]]:
    """Reuse original one-minute features and usable-row mask; never rebuild/fetch data."""
    from hft_forecast.ml.config import ExperimentConfig
    from hft_forecast.ml.datasets import usable_rows

    config = ExperimentConfig.load(config_path)
    if config.horizon.grid.value != "1min":
        raise ValueError("Use the original 1min h5m config, not a config changed to 5s")
    directory = data_dir / "features" / config.dataset_hash()
    files = [directory / f"{s}.parquet" for s in config.data.instruments]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise ValueError(
            f"Original complete 1min feature cache is required; missing: {missing[:3]}"
        )
    parts = []
    keep = set(requested or ["f_imbalance", "f_microprice_bps", "f_logret_5"])
    if "reversal_5m" in keep:
        keep.add("f_logret_5")
    for path in files:
        frame = usable_rows(pl.read_parquet(path))
        parts.append(
            frame.select(
                *KEYS,
                *[c for c in frame.columns if c in keep],
                pl.col("mid").alias("decision_mid"),
            )
        )
    return pl.concat(parts), [config_path, *files]


def prediction_scores(path: Path, model: str | None) -> pl.DataFrame:
    """Select exactly one existing model's out-of-sample prediction rows."""
    frame = pl.read_parquet(path)
    if "model" not in frame.columns or "fold" not in frame.columns:
        raise ValueError("Predictions need model and fold columns from the existing pipeline")
    names = frame["model"].unique().sort().to_list()
    selected = [n for n in names if model is None or n == model or n.startswith(model + "@")]
    if len(selected) != 1:
        raise ValueError(f"Select exactly one --model; matched {selected} from {names}")
    frame = frame.filter(pl.col("model") == selected[0])
    if frame["fold"].is_null().any() or (frame["fold"] < 0).any():
        raise ValueError("Predictions must contain only nonnegative OOS fold IDs")
    return utc_frame(frame).select(
        *KEYS, "y_hat_logret", (pl.col("p_up") - pl.col("p_down")).alias("direction_score")
    )


def load_scores(args: argparse.Namespace) -> tuple[pl.DataFrame, list[str], list[Path]]:
    """Accept the original feature cache, explicit frozen score files, and/or predictions."""
    sources: list[Path] = []
    frame = None
    if args.scores_config:
        if args.data_dir is None:
            raise ValueError("--scores-config needs --data-dir or HFTF_DATA_DIR")
        frame, sources = feature_scores(args.scores_config, args.data_dir, args.score)
    elif args.scores:
        sources = parquet_files(args.scores)
        frame = pl.concat([pl.read_parquet(p) for p in sources], how="diagonal_relaxed")
        if "label_valid" in frame.columns:
            frame = frame.filter(pl.col("label_valid"))
    if frame is not None:
        frame = utc_frame(frame)
        if "mid" in frame.columns and "decision_mid" not in frame.columns:
            frame = frame.with_columns(pl.col("mid").alias("decision_mid"))
        if "f_logret_5" in frame.columns:
            frame = frame.with_columns((-pl.col("f_logret_5")).alias("reversal_5m"))
    if args.predictions:
        pred = prediction_scores(args.predictions, args.model)
        frame = pred if frame is None else frame.join(pred, on=KEYS, how="inner", validate="1:1")
        sources.append(args.predictions)
    if frame is None:
        raise ValueError("Provide --scores-config, --scores, --predictions, or --demo")
    defaults = ["f_imbalance", "f_microprice_bps", "reversal_5m", "y_hat_logret", "direction_score"]
    columns = args.score or [c for c in defaults if c in frame.columns]
    if not columns:
        raise ValueError("No default score found; specify --score COLUMN")
    return normalize_scores(frame, columns), columns, sources


def datetime_utc(value: np.datetime64) -> datetime:
    """Convert calendar UTC bounds to aware Python datetimes for Polars filters."""
    return datetime.fromtimestamp(int(value.astype("datetime64[us]").astype(np.int64)) / 1e6, UTC)


def evaluate_files(
    scores: pl.DataFrame,
    files: list[Path],
    columns: list[str],
    settings: Settings,
    out: Path,
    start: date | None = None,
    end: date | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read only one regular session of five-second quote bars at a time."""
    local_date = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()
    if start:
        scores = scores.filter(local_date >= start)
    if end:
        scores = scores.filter(local_date <= end)
    if scores.is_empty():
        raise ValueError("No decisions in requested date range")
    scores.write_parquet(out / "decision_scores.parquet")
    scan = pl.scan_parquet(files)
    schema = scan.collect_schema()
    required = {*KEYS, "bid", "ask"}
    if not required <= set(schema.names()):
        raise ValueError(f"5s quote files missing {sorted(required - set(schema.names()))}")
    timestamp_type = schema["timestamp"]
    if not isinstance(timestamp_type, pl.Datetime):
        raise ValueError("Five-second timestamp must be a Datetime column")
    ts = pl.col("timestamp").dt.cast_time_unit("us")
    ts = (
        ts.dt.replace_time_zone("UTC")
        if timestamp_type.time_zone is None
        else ts.dt.convert_time_zone("UTC")
    )
    scan = scan.with_columns(ts).select(
        *KEYS, "bid", "ask", *[c for c in ("mid", "is_stale") if c in schema]
    )
    daily_parts, coverage_parts = [], []
    calendar = TradingCalendar()
    dates = scores.select(local_date.alias("date"))["date"].unique().sort().to_list()
    for i, day in enumerate(dates):
        open_np, close_np = calendar.session_bounds(day)
        opened, closed = datetime_utc(open_np), datetime_utc(close_np)
        day_scores = scores.filter(local_date == day)
        regular = day_scores.filter(
            (pl.col("timestamp") > opened) & (pl.col("timestamp") <= closed)
        )
        symbols = regular["instrument_id"].unique().to_list()
        raw = scan.filter(
            (pl.col("timestamp") > opened)
            & (pl.col("timestamp") <= closed)
            & pl.col("instrument_id").is_in(symbols)
        ).collect()
        bars = normalize_bars(raw, settings.exclude_stale)
        aligned, coverage = align_labels(regular, bars, columns, settings)
        minute = minute_correlations(aligned, columns, settings)
        valid_minutes = minute["timestamp"].n_unique()
        for row in coverage:
            row.update(
                date=day,
                input_decision_rows=day_scores.height,
                outside_regular_session_rows=day_scores.height - regular.height,
                evaluated_minutes=valid_minutes,
                evaluated_stock_minutes=int(
                    minute.filter((pl.col("score") == columns[0]) & (pl.col("delay_seconds") == 0))[
                        "n_stocks"
                    ].sum()
                ),
            )
        coverage_parts.extend(coverage)
        if not minute.is_empty():
            daily_parts.append(
                minute.group_by(["score", "delay_seconds"])
                .agg(
                    *[pl.col(c).mean() for c in METRICS],
                    pl.len().alias("n_minutes"),
                    pl.col("n_stocks").sum().alias("n_stock_minutes"),
                )
                .with_columns(pl.lit(day).alias("date"))
            )
            # A compact research audit trail; no N x delay observation panel is stored.
            part_dir = out / "minute_ic"
            part_dir.mkdir(exist_ok=True)
            minute.write_parquet(part_dir / f"{day}.parquet")
        if i % 10 == 0 or i == len(dates) - 1:
            print(
                f"{day}: {regular.height:,} decisions, {valid_minutes} common minutes", flush=True
            )
    pl.DataFrame(coverage_parts).write_csv(out / "coverage.csv")
    if not daily_parts:
        raise ValueError(
            "No valid cross sections: inspect coverage.csv, data overlap and --min-stocks"
        )
    daily = pl.concat(daily_parts).sort(["date", "score", "delay_seconds"])
    daily.write_csv(out / "daily_ic.csv")
    summary = summarize(daily, settings)
    summary.write_csv(out / "decay_summary.csv")
    return daily, summary


def plot_results(summary: pl.DataFrame, out: Path, demo: bool) -> None:
    """Export standalone scientific figures; bands are pointwise day-block intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    title = "SYNTHETIC DEMO - NOT MARKET EVIDENCE" if demo else "Fixed-score signal decay"
    for change in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        for ax, metric in zip(axes, ("rank_ic", "pearson_ic"), strict=True):
            for score in sorted(summary["score"].unique().to_list()):
                rows = summary.filter(
                    (pl.col("score") == score) & (pl.col("metric") == metric)
                ).sort("delay_seconds")
                center, low, high = (
                    ("delta_vs_d0", "delta_ci_low", "delta_ci_high")
                    if change
                    else ("ic", "ci_low", "ci_high")
                )
                x = rows["delay_seconds"].to_numpy()
                (line,) = ax.plot(x, rows[center].to_numpy(), marker="o", ms=4, label=score)
                ax.fill_between(
                    x,
                    rows[low].to_numpy(),
                    rows[high].to_numpy(),
                    color=line.get_color(),
                    alpha=0.13,
                )
            ax.axhline(0, color="black", lw=0.8, ls="--")
            ax.set(
                xlabel="Delay d (seconds)",
                ylabel="IC(d) - IC(0)" if change else "Mean daily IC",
                title="Spearman Rank IC" if metric == "rank_ic" else "Pearson IC",
            )
            ax.grid(alpha=0.15)
            ax.legend(fontsize=8)
        hold = summary["hold_seconds"][0]
        fig.suptitle(
            f"{title}\nMinute decisions; hold {hold}s; shaded: pointwise 95% day-block CI",
            fontsize=11,
        )
        name = "decay_paired_change" if change else "decay_ic"
        fig.savefig(out / f"{name}.png", dpi=180)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)


def make_demo(directory: Path, seed: int = 42) -> tuple[pl.DataFrame, list[Path]]:
    """Plant a deliberately short-lived signal solely for end-to-end validation."""
    rng = np.random.default_rng(seed)
    calendar = TradingCalendar()
    days = calendar.sessions(date(2024, 3, 1), date(2024, 4, 5))[:24]
    directory.mkdir()
    scores, files = [], []
    for day in days:
        opened, closed = calendar.session_bounds(day)
        times = np.arange(
            opened + np.timedelta64(5, "s"), closed + np.timedelta64(5, "s"), np.timedelta64(5, "s")
        ).astype("datetime64[us]")
        parts = []
        for stock in range(12):
            qi = np.repeat(rng.uniform(-0.8, 0.8, len(times) // 12), 12)
            increments = rng.normal(0, 2e-5, len(times))
            # A score observed at the minute end moves the mid at the NEXT 5s bar.
            increments[12::12] += 9e-5 * qi[11:-1:12]
            mid = (100 + stock * 7) * np.exp(np.cumsum(increments))
            part = pl.DataFrame(
                {
                    "timestamp": times,
                    "instrument_id": f"DEMO{stock:02d}",
                    "bid": mid - 0.01,
                    "ask": mid + 0.01,
                    "mid": mid,
                    "bid_size": 100 * (1 + qi),
                    "ask_size": 100 * (1 - qi),
                    "is_stale": np.zeros(len(times), dtype=bool),
                }
            )
            part = part.with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
            parts.append(part)
            scores.append(
                part.filter(
                    (pl.col("timestamp").dt.epoch("us") % 60_000_000 == 0)
                    & (pl.col("timestamp") >= datetime_utc(opened + np.timedelta64(30, "m")))
                ).select(
                    *KEYS,
                    (
                        (pl.col("bid_size") - pl.col("ask_size"))
                        / (pl.col("bid_size") + pl.col("ask_size"))
                    ).alias("f_imbalance"),
                )
            )
        path = directory / f"SYNTHETIC_{day}.parquet"
        pl.concat(parts).sort(KEYS).write_parquet(path, row_group_size=12_000)
        files.append(path)
    return pl.concat(scores), files


def file_record(path: Path) -> dict[str, Any]:
    """Record local provenance without claiming an unchecked content hash."""
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_report(out: Path, summary: pl.DataFrame, settings: Settings, demo: bool) -> None:
    """Write an interpretation guide that does not equate insignificant IC with extinction."""
    days = summary["n_days"][0]
    lines = [
        "# Signal decay with fixed scores and second-level delays",
        "",
        "**Synthetic demonstration, not market evidence.**"
        if demo
        else "**Analysis of supplied inputs; no model retraining.**",
        "",
        f"Decision grid: 1 minute; future quote grid: 5 seconds; hold: {settings.hold_seconds}s.",
        f"Delays: {list(settings.delays)} seconds; evaluable OOS/research dates: {days}.",
        "",
        "Target: log Mid(t+d+hold) - log Mid(t+d), where Mid=(bid+ask)/2.",
        "For d=30 and hold=300, entry is t+30s and exit is t+330s.",
        "",
        "Frozen scores are saved in decision_scores.parquet. Future prices are matched exactly; "
        "there is no interpolation, score resampling or retraining.",
        "All delays and scores use common stocks at each decision. After dropping minutes "
        "with any undefined correlation, all curves also use common minutes.",
        "IC is computed across stocks per minute, averaged within each date, then averaged "
        "equally across dates. coverage.csv retains counts before and after common filtering.",
        "",
        f"95% intervals: {settings.bootstrap_samples} circular moving date-block draws, "
        f"block length {settings.block_days} valid dates, seed={settings.seed}.",
        "PNG/PDF shading is pointwise; decay_summary.csv also provides simultaneous bands "
        "across delays within each score/metric.",
        "Paired changes share dates and bootstrap indices. There is no joint correction "
        "across scores/metrics. Fewer than 20 dates should be treated as a pilot.",
        "",
        "| score | delay(s) | Rank IC | 95% CI | change vs d=0 | paired 95% CI |",
        "|---|---:|---:|---|---:|---|",
    ]
    for row in summary.filter(pl.col("metric") == "rank_ic").iter_rows(named=True):

        def number(value: Any) -> str:
            return "NA" if value is None else f"{value:.5f}"

        lines.append(
            f"| {row['score']} | {row['delay_seconds']} | {number(row['ic'])} | "
            f"[{number(row['ci_low'])}, {number(row['ci_high'])}] | {number(row['delta_vs_d0'])} | "
            f"[{number(row['delta_ci_low'])}, {number(row['delta_ci_high'])}] |"
        )
    lines += [
        "",
        "Interpretation limits:",
        "",
        "- A confidence interval containing zero does not prove zero signal. Consider its "
        "width and the paired change relative to d=0.",
        "- A shifted five-minute label removes the earliest d seconds and adds d seconds "
        "at the end. Decay alone does not locate all alpha in the removed interval.",
        "- No observations lie between tested delays; timing finer than the 5-second "
        "grid cannot be identified.",
        "- These are future midpoint labels, not actual fills or net returns; the curves "
        "do not establish execution profitability.",
        "- Observable stale-flagged quotes are retained and reported by default. "
        "--exclude-stale selects on future quote status and is a sensitivity analysis.",
        "- --scores-config inherits the original usable_rows mask. --predictions checks "
        "fold markers only; the original OOS provenance still needs an audit.",
        "- If the group has already examined H2, further exploration is not an untouched holdout.",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    """Define explicit local inputs; no implicit WRDS access or configuration edits."""
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--scores-config", type=Path, help="Original 1min config; reuse its complete feature cache"
    )
    source.add_argument(
        "--scores",
        type=Path,
        nargs="+",
        help="Explicit frozen minute-score Parquet files/directory",
    )
    source.add_argument(
        "--demo", action="store_true", help="SYNTHETIC validation only, never market evidence"
    )
    p.add_argument("--data-dir", type=Path, default=os.environ.get("HFTF_DATA_DIR"))
    bars = p.add_mutually_exclusive_group()
    bars.add_argument(
        "--bars-cache", type=Path, help="HFTF data directory with latest cumulative 5s TAQ cache"
    )
    bars.add_argument(
        "--bars-5s", type=Path, nargs="+", help="Curated canonical 5s quote Parquet files/directory"
    )
    p.add_argument(
        "--predictions",
        type=Path,
        help="Existing run's predictions.parquet; restrict all scores to its keys",
    )
    p.add_argument("--model", help="One model registry name or exact name@version")
    p.add_argument("--score", action="append", help="Repeat for chosen fixed score columns")
    p.add_argument("--delays", type=int, nargs="+", default=list(DEFAULT_DELAYS))
    p.add_argument("--hold-seconds", type=int, default=300)
    p.add_argument("--min-stocks", type=int, default=5)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--block-days", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-stale", action="store_true")
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    return p


def main() -> None:
    """Run the offline, fixed-score analysis and save its provenance and interpretation."""
    args = parser().parse_args()
    try:
        settings = Settings(
            tuple(args.delays),
            args.hold_seconds,
            args.min_stocks,
            args.bootstrap_samples,
            args.block_days,
            args.seed,
            args.exclude_stale,
        )
        if args.start and args.end and args.start > args.end:
            raise ValueError("--start must not be after --end")
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError(
                "Output directory must be empty; choose a new path to preserve past analyses"
            )
        args.out.mkdir(parents=True, exist_ok=True)
        if args.demo:
            if args.predictions or args.bars_cache or args.bars_5s or args.score:
                raise ValueError("--demo cannot mix real inputs or custom scores")
            scores, files = make_demo(args.out / "SYNTHETIC_INPUTS", settings.seed)
            columns = ["f_imbalance"]
            sources: list[Path] = []
            scores = normalize_scores(scores, columns)
        else:
            scores, columns, sources = load_scores(args)
            root = args.bars_cache or args.data_dir
            files = (
                parquet_files(args.bars_5s) if args.bars_5s else cache_files(root) if root else []
            )
            if not files:
                raise ValueError("Provide --bars-5s or --bars-cache; no real quote data is bundled")
        daily, summary = evaluate_files(
            scores, files, columns, settings, args.out, args.start, args.end
        )
        plot_results(summary, args.out, args.demo)
        write_report(args.out, summary, settings, args.demo)
        score_hash = hashlib.sha256((args.out / "decision_scores.parquet").read_bytes()).hexdigest()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        manifest = {
            "created_utc": datetime.now(UTC).isoformat(),
            "synthetic_demo": args.demo,
            "settings": asdict(settings),
            "scores": columns,
            "python": platform.python_version(),
            "polars": pl.__version__,
            "numpy": np.__version__,
            "git_commit": commit.stdout.strip(),
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_files": [file_record(p) for p in sources],
            "quote_files": [file_record(p) for p in files],
            "decision_scores_sha256": score_hash,
            "decision_grid_seconds": 60,
            "start": str(args.start) if args.start else None,
            "end": str(args.end) if args.end else None,
            "first_evaluated_date": str(daily["date"].min()),
            "last_evaluated_date": str(daily["date"].max()),
            "notes": "No fitting. Quote provenance is size/mtime, not content hashes. "
            "Naive canonical timestamps assumed UTC. Inspect source OOS provenance separately.",
        }
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Saved {'SYNTHETIC DEMO' if args.demo else 'analysis'} to {args.out.resolve()}")
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"Signal-decay input error: {exc}")


if __name__ == "__main__":
    main()
