"""Scientific invariants of fixed-score decay analysis, using known synthetic inputs."""

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from hft_forecast.ml.horizons.h5m.signal_decay import (
    Settings,
    align_labels,
    cache_files,
    evaluate_files,
    feature_scores,
    minute_correlations,
    normalize_bars,
    normalize_scores,
    prediction_scores,
    summarize,
)


def quotes(start=None, n=100, stocks=6):
    start = start or datetime(2024, 3, 1, 15, 0, tzinfo=UTC)
    rng = np.random.default_rng(123)
    parts = []
    for s in range(stocks):
        mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
        parts.append(
            pl.DataFrame(
                {
                    "timestamp": [start + timedelta(seconds=5 * i) for i in range(n)],
                    "instrument_id": [f"S{s}"] * n,
                    "bid": mid - 0.01,
                    "ask": mid + 0.01,
                    "mid": mid,
                    "is_stale": [False] * n,
                }
            )
        )
    return pl.concat(parts)


def scores(bars):
    first = bars["timestamp"].min()
    return normalize_scores(
        pl.DataFrame(
            {
                "timestamp": [first] * 6,
                "instrument_id": [f"S{s}" for s in range(6)],
                "s": np.arange(6, dtype=float),
            }
        ),
        ["s"],
    )


def test_thirty_second_delay_holds_to_330_seconds_without_changing_scores():
    raw = quotes()
    frozen = scores(raw)
    before = frozen.clone()
    aligned, _ = align_labels(frozen, normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    one = raw.filter(pl.col("instrument_id") == "S2")
    got = aligned.filter(pl.col("instrument_id") == "S2")["_return_30"][0]
    assert got == pytest.approx(np.log(one["mid"][66] / one["mid"][6]))
    assert frozen.equals(before)
    assert aligned["s"].to_list() == frozen["s"].to_list()


def test_missing_endpoint_does_not_turn_row_shift_into_wrong_time_horizon():
    raw = quotes()
    frozen = scores(raw)
    missing = frozen["timestamp"][0] + timedelta(seconds=30)
    raw = raw.filter(~((pl.col("instrument_id") == "S0") & (pl.col("timestamp") == missing)))
    aligned, coverage = align_labels(frozen, normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    assert [r["available_endpoint_rows"] for r in coverage] == [6, 5]
    assert [r["common_endpoint_rows"] for r in coverage] == [5, 5]
    assert "S0" not in aligned["instrument_id"].to_list()


def test_original_decision_midpoint_is_audited_without_changing_scores_or_population():
    raw = quotes()
    frozen = scores(raw)
    current = raw.filter(pl.col("timestamp") == frozen["timestamp"][0]).select(
        "timestamp", "instrument_id", pl.col("mid").alias("decision_mid")
    )
    frozen = normalize_scores(frozen.join(current, on=["timestamp", "instrument_id"]), ["s"])
    _, cov = align_labels(frozen, normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    assert cov[0]["decision_mid_compared_rows"] == 6
    assert cov[0]["decision_mid_gap_gt_0_01bps_rows"] == 0
    shifted = frozen.with_columns((pl.col("decision_mid") * 1.001).alias("decision_mid"))
    aligned, cov = align_labels(shifted, normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    assert cov[0]["decision_mid_gap_gt_0_01bps_rows"] == 6
    assert aligned.height == 6
    assert aligned["s"].equals(frozen["s"])


def test_stale_policy_is_explicit_and_uses_common_support():
    raw = quotes()
    frozen = scores(raw)
    at = frozen["timestamp"][0] + timedelta(seconds=30)
    raw = raw.with_columns(
        ((pl.col("instrument_id") == "S0") & (pl.col("timestamp") == at)).alias("is_stale")
    )
    keep, cov = align_labels(frozen, normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    drop, _ = align_labels(
        frozen, normalize_bars(raw), ["s"], Settings(delays=(0, 30), exclude_stale=True)
    )
    assert keep.height == 6 and drop.height == 5
    assert cov[1]["stale_endpoint_share"] == pytest.approx(1 / 6)


@pytest.mark.parametrize("bad", ["minute", "duplicate", "mid", "trade", "offgrid"])
def test_rejects_data_that_cannot_support_second_level_midpoint_labels(bad):
    raw = quotes()
    if bad == "minute":
        raw = raw.filter(pl.col("timestamp").dt.epoch("us") % 60_000_000 == 0)
    elif bad == "duplicate":
        raw = pl.concat([raw, raw.head(1)])
    elif bad == "mid":
        raw = raw.with_columns((pl.col("mid") + 1).alias("mid"))
    elif bad == "trade":
        raw = raw.drop("bid", "ask").rename({"mid": "close"})
    else:
        raw = raw.with_columns(pl.col("timestamp") + pl.duration(seconds=1))
    with pytest.raises(ValueError):
        normalize_bars(raw)


def test_minute_decisions_are_preserved_instead_of_upsampled_to_5s():
    raw = scores(quotes()).with_columns(pl.col("timestamp") + pl.duration(seconds=5))
    with pytest.raises(ValueError, match="minute decisions"):
        normalize_scores(raw, ["s"])


def test_timezone_conversion_preserves_absolute_decision_time():
    original = scores(quotes())
    ny = original.with_columns(pl.col("timestamp").dt.convert_time_zone("America/New_York"))
    assert normalize_scores(ny, ["s"]).equals(original)


def test_undefined_correlations_are_not_reported_as_zero():
    raw = quotes()
    aligned, _ = align_labels(scores(raw), normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    constant = aligned.with_columns(pl.lit(0.0).alias("_return_30"))
    assert minute_correlations(constant, ["s"], Settings(delays=(0, 30))).is_empty()


def test_correlations_use_cross_section_and_same_stock_minute_support():
    raw = quotes()
    aligned, _ = align_labels(scores(raw), normalize_bars(raw), ["s"], Settings(delays=(0, 30)))
    aligned = aligned.with_columns(
        pl.col("s").alias("_return_0"), (-pl.col("s")).alias("_return_30")
    )
    got = minute_correlations(aligned, ["s"], Settings(delays=(0, 30)))
    assert got["n_stocks"].to_list() == [6, 6]
    assert got["rank_ic"].to_list() == pytest.approx([1, -1])
    assert got["pearson_ic"].to_list() == pytest.approx([1, -1])


def test_day_block_intervals_are_paired_reproducible_and_day_weighted():
    rows = []
    for d in range(24):
        for delay in (0, 30):
            value = d / 1000 - (0.02 if delay else 0)
            rows.append(
                {
                    "date": date(2024, 3, 1) + timedelta(days=d),
                    "score": "s",
                    "delay_seconds": delay,
                    "pearson_ic": value,
                    "rank_ic": value,
                    "n_minutes": 1 if d < 12 else 100,
                }
            )
    daily = pl.DataFrame(rows)
    spec = Settings(delays=(0, 30), bootstrap_samples=300)
    summary = summarize(daily, spec)
    assert summary.equals(summarize(daily, spec))
    zero = summary.filter((pl.col("metric") == "rank_ic") & (pl.col("delay_seconds") == 0))
    late = summary.filter((pl.col("metric") == "rank_ic") & (pl.col("delay_seconds") == 30))
    assert zero["ic"][0] == pytest.approx(0.0115)
    assert zero["delta_ci_low"][0] == 0 == zero["delta_ci_high"][0]
    assert late["delta_ci_low"][0] == pytest.approx(-0.02)
    assert late["delta_ci_high"][0] == pytest.approx(-0.02)


def test_one_day_does_not_invent_an_inferential_interval():
    daily = pl.DataFrame(
        {
            "date": [date(2024, 3, 1)],
            "score": ["s"],
            "delay_seconds": [0],
            "pearson_ic": [0.1],
            "rank_ic": [0.2],
        }
    )
    summary = summarize(daily, Settings(delays=(0,), bootstrap_samples=100))
    assert summary["ci_low"].null_count() == 2


def test_early_close_and_close_crossing_labels_are_guarded(tmp_path):
    raw = quotes(datetime(2024, 7, 3, 16, 50, tzinfo=UTC), n=241)
    first = scores(raw)
    late = first.with_columns(pl.col("timestamp") + pl.duration(minutes=6))
    frozen = pl.concat([first, late])
    source = tmp_path / "quotes.parquet"
    raw.write_parquet(source)
    out = tmp_path / "out"
    out.mkdir()
    daily, _ = evaluate_files(
        frozen, [source], ["s"], Settings(delays=(0, 30), bootstrap_samples=100), out
    )
    assert daily["n_minutes"].to_list() == [1, 1]
    coverage = pl.read_csv(out / "coverage.csv")
    assert coverage["candidate_rows"].to_list() == [12, 12]
    assert coverage["common_endpoint_rows"].to_list() == [6, 6]
    assert pl.read_parquet(out / "decision_scores.parquet").equals(frozen)


def test_cache_reader_selects_latest_version_only(tmp_path):
    directory = tmp_path / "cache" / "key"
    directory.mkdir(parents=True)
    for version in (1, 2):
        pl.DataFrame({"v": [version]}).write_parquet(directory / f"v{version:04d}.parquet")
    meta = {
        "request": {"source": "wrds_taq", "dataset": "taq_nbbo_bars", "instruments": ["AAPL"]},
        "frequency": "5s",
        "versions": [{"file": "v0001.parquet"}, {"file": "v0002.parquet"}],
    }
    (directory / "meta.json").write_text(json.dumps(meta))
    assert cache_files(tmp_path) == [(directory / "v0002.parquet").resolve()]
    with pytest.raises(ValueError, match="1min bars are insufficient"):
        cache_files(tmp_path, "1min")


def test_prediction_selection_requires_one_model_and_nonnegative_oos_folds(tmp_path):
    source = scores(quotes()).with_columns(
        pl.lit("ridge@1.0.0").alias("model"),
        pl.lit(0).alias("fold"),
        pl.lit(0.4).alias("p_up"),
        pl.lit(0.3).alias("p_down"),
        pl.col("s").alias("y_hat_logret"),
    )
    other = source.with_columns(pl.lit("zero@1.0.0").alias("model"))
    path = tmp_path / "predictions.parquet"
    pl.concat([source, other]).write_parquet(path)
    with pytest.raises(ValueError, match="exactly one"):
        prediction_scores(path, None)
    got = prediction_scores(path, "ridge")
    assert got.height == 6 and got["direction_score"].to_list() == pytest.approx([0.1] * 6)
    source.with_columns(pl.lit(-1).alias("fold")).write_parquet(path)
    with pytest.raises(ValueError, match="OOS"):
        prediction_scores(path, "ridge")


def test_missing_original_feature_cache_never_triggers_a_data_fetch(tmp_path):
    from pathlib import Path

    config = Path(__file__).parents[3] / "backend/hft_forecast/ml/horizons/h5m/config_taq.yaml"
    with pytest.raises(ValueError, match="complete 1min feature cache"):
        feature_scores(config, tmp_path)


def test_original_feature_values_and_usable_row_mask_are_reused_verbatim(tmp_path):
    from hft_forecast.ml.config import ExperimentConfig

    config = ExperimentConfig.model_validate(
        {
            "experiment": "h5m",
            "data": {
                "source": "synthetic",
                "dataset": "quotes",
                "instruments": ["AAA", "BBB"],
                "start": "2024-03-01",
                "end": "2024-03-01",
                "frequency": "1min",
            },
        }
    )
    path = tmp_path / "original.json"
    path.write_text(config.model_dump_json())
    directory = tmp_path / "features" / config.dataset_hash()
    directory.mkdir(parents=True)
    for symbol in config.data.instruments:
        pl.DataFrame(
            {
                "timestamp": [datetime(2024, 3, 1, 15, m, tzinfo=UTC) for m in range(2)],
                "instrument_id": [symbol] * 2,
                "mid": [100.0, 101.0],
                "label_valid": [True, True],
                "f_imbalance": [0.123, 0.456],
                "f_logret_5": [0.02, 0.03],
                "f_other_original_feature": [1.0, None],
            }
        ).write_parquet(directory / f"{symbol}.parquet")
    frozen, _ = feature_scores(path, tmp_path)
    assert frozen.height == 2  # the original OTHER feature's null is still respected
    assert frozen["f_imbalance"].to_list() == [0.123, 0.123]
    assert frozen["f_logret_5"].to_list() == [0.02, 0.02]
    assert frozen["decision_mid"].to_list() == [100.0, 100.0]


@pytest.mark.parametrize("delays", [(5, 10), (0, 10, 5), (0, 1), (0, 5, 5)])
def test_delay_specification_is_validated(delays):
    with pytest.raises(ValueError):
        Settings(delays=delays)
