"""The three shared metrics, following 1min/run_metrics.py without half-spread costs."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from hft_forecast.ml.base import DIRECTION, FWD_LOGRET, SESSION_ID
from hft_forecast.ml.horizons.h5m.shared.config import BenchmarkConfig


def non_overlapping(frame: pl.DataFrame, horizon_seconds: int = 300) -> pl.DataFrame:
    """Use fixed exchange-open clock anchors, not row positions that move across gaps."""
    return frame.filter((pl.col("seconds_since_open").cast(pl.Int64) % horizon_seconds) == 0).sort(
        "timestamp", "instrument_id"
    )


def rank_ic(frame: pl.DataFrame) -> float:
    """Spearman correlation, undefined for constant or insufficient samples."""
    x, y = frame["y_hat_logret"].to_numpy(), frame[FWD_LOGRET].to_numpy()
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def balanced_lift(frame: pl.DataFrame) -> float:
    """Three-class balanced accuracy minus 1/3; undefined when any class is absent."""
    truth = frame[DIRECTION].to_numpy()
    predicted = np.array([-1, 0, 1])[frame.select("p_down", "p_flat", "p_up").to_numpy().argmax(1)]
    if any(not np.any(truth == value) for value in (-1, 0, 1)):
        return float("nan")
    return float(np.mean([(predicted[truth == c] == c).mean() for c in (-1, 0, 1)]) - 1 / 3)


def mean_t(values: np.ndarray) -> float:
    """Student t of daily IC observations; never use the pooled stock-minute row count."""
    clean = values[np.isfinite(values)]
    if len(clean) < 2 or clean.std(ddof=1) == 0:
        return float("nan")
    return float(clean.mean() / (clean.std(ddof=1) / np.sqrt(len(clean))))


def evaluate(
    predictions: pl.DataFrame, config: BenchmarkConfig
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Report frozen-label metrics and full spread plus all explicitly supplied charges.

    The pooled OOS absolute-score decile follows 1min's descriptive metric. It is not a
    causal trading threshold or an execution backtest. Averaged labels at 300s spacing
    share the adjacent endpoint window; horizon sampling is not an independence claim.
    """
    extra = config.costs.additional_bps()
    if predictions.is_empty():
        raise ValueError("No valid horizon observations to score")
    if predictions.select("model", "timestamp", "instrument_id").is_duplicated().any():
        raise ValueError("Duplicate prediction keys")
    needed = ["p_down", "p_flat", "p_up", "y_hat_logret", FWD_LOGRET, "spread_bps"]
    if not predictions.select(
        pl.all_horizontal([pl.col(c).is_finite().fill_null(False) for c in needed]).all()
    ).item():
        raise ValueError("Nonfinite values in shared metric inputs")
    if predictions.filter(pl.col("spread_bps") < 0).height:
        raise ValueError("Negative quoted spread")
    probs = predictions.select("p_down", "p_flat", "p_up").to_numpy()
    if np.any((probs < 0) | (probs > 1)) or not np.allclose(probs.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid class probabilities")
    n_models = predictions["model"].n_unique()
    common = predictions.group_by("timestamp", "instrument_id").agg(
        pl.col("model").n_unique().alias("models")
    )
    if common.filter(pl.col("models") != n_models).height:
        raise ValueError("Models must be evaluated on identical prediction keys")
    rows, daily_parts = [], []
    for (model,), frame in predictions.group_by("model", maintain_order=True):
        sampled = non_overlapping(frame, config.horizon.seconds)
        if sampled.is_empty():
            raise ValueError("No observations on the common 300s decision clock")
        days = [
            {"model": model, SESSION_ID: day[0], "ic": rank_ic(part), "rows": part.height}
            for day, part in sampled.group_by(SESSION_ID, maintain_order=True)
        ]
        daily = pl.DataFrame(days)
        daily_parts.append(daily)
        scores = sampled["y_hat_logret"].to_numpy()
        cutoff = float(np.quantile(np.abs(scores), 0.9))
        selected = sampled.filter(pl.col("y_hat_logret").abs() >= cutoff)
        # Keep 1min's log-bps edge convention so the cross-group ratio uses the same units.
        gross = (
            float(
                (
                    np.sign(selected["y_hat_logret"].to_numpy()) * selected[FWD_LOGRET].to_numpy()
                ).mean()
            )
            * 1e4
        )
        spread = float(selected["spread_bps"].to_numpy().mean())
        cost = spread + extra
        daily_values = daily["ic"].to_numpy()
        good = daily_values[np.isfinite(daily_values)]
        rows.append(
            {
                "horizon": "h5m",
                "market": "US L1",
                "model": model,
                "protocol": config.protocol,
                "purpose": config.purpose,
                "n_names": sampled["instrument_id"].n_unique(),
                "n_sessions": sampled[SESSION_ID].n_unique(),
                "n_rows_nonoverlap": sampled.height,
                "bal_acc_lift": balanced_lift(sampled),
                "ic": rank_ic(sampled),
                "ic_daily_mean": float(good.mean()) if len(good) else float("nan"),
                "ic_t": mean_t(daily_values),
                "n_ic_days": len(good),
                "gross_bps_top_decile": gross,
                "full_spread_bps": spread,
                "fees_bps": config.costs.fees_bps,
                "taxes_bps": config.costs.taxes_bps,
                "roundtrip_cost_bps": cost,
                "coverage_ratio": gross / cost if cost > 0 else float("nan"),
                "n_top_decile": selected.height,
                "cost_source": config.costs.source,
                "decile_definition": "pooled OOS |forecast| top decile; diagnostic, not execution",
            }
        )
    return pl.DataFrame(rows), pl.concat(daily_parts)
