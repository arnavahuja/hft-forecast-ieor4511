"""Re-run the old h5m metric definitions on the reproduced return head, not an old run."""

import argparse

# ruff: noqa: D103
from pathlib import Path

import polars as pl

from hft_forecast.ml.horizons.h5m.scripts.eval_h5m import metrics


def run(predictions: Path, quotes: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pred = pl.read_parquet(predictions)
    price = (
        pl.scan_parquet(sorted(quotes.glob("*.parquet")))
        .select("timestamp", "instrument_id", "mid", "bid", "ask")
        .collect()
        .sort("instrument_id", "timestamp")
    )
    price = price.with_columns(
        pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date().alias("session_id")
    )
    g = ["instrument_id", "session_id"]
    lm = pl.col("mid").log()
    price = price.with_columns(
        ((lm.shift(-6).over(g) - lm.shift(-1).over(g)) * 1e4).alias("r"),
        ((pl.col("ask") - pl.col("bid")) / pl.col("mid") * 1e4).alias("spr"),
    )
    joined = price.join(
        pred.select("timestamp", "instrument_id", "y_hat_logret", "legacy_label_valid"),
        on=["timestamp", "instrument_id"],
    )
    rows = []
    for sample, sample_frame in [
        ("legacy_future_label_mask", joined.filter(pl.col("legacy_label_valid"))),
        ("causal_decision_mask", joined),
    ]:
        frame = sample_frame.with_columns(
            pl.col("y_hat_logret").alias("s_ret"),
            (pl.col("y_hat_logret") * 1e4 / pl.col("spr")).alias("s_cost"),
        )
        for column in ["s_ret", "s_cost"]:
            result = metrics(frame, column, selective=column == "s_ret")
            rows.append({"sample": sample, "score": column, "n_rows": frame.height, **result})
    pl.DataFrame(rows).write_csv(out / "legacy_metric_crosscheck.csv")
    profile = joined.select(
        pl.len().alias("n_rows"),
        (pl.col("y_hat_logret").abs() * 1e4).median().alias("median_abs_pred_log_bps"),
        (pl.col("y_hat_logret").abs() * 1e4).quantile(0.99).alias("p99_abs_pred_log_bps"),
        pl.col("spr").median().alias("median_spread_bps"),
        pl.col("spr").mean().alias("mean_spread_bps"),
        *[
            ((pl.col("y_hat_logret").exp() - 1).abs() * 1e4 > k * pl.col("spr"))
            .mean()
            .alias(f"eligible_share_k_{k:g}")
            for k in [0.5, 1, 1.5, 2]
        ],
    )
    profile.write_csv(out / "forecast_cost_profile.csv")
    print(pl.DataFrame(rows).select("sample", "score", "ic_cs", "ls_bps", "ls_cost", "ls_net"))
    print(profile)


def main() -> None:
    """Check the original pair metric and forecast magnitudes without fitting a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.predictions, args.quotes, args.out)


if __name__ == "__main__":
    main()
