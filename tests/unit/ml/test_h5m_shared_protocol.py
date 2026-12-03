from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from hft_forecast.core.calendar import TradingCalendar
from hft_forecast.core.run_config import PluginRef
from hft_forecast.ml.base import DIRECTION, FWD_LOGRET, LABEL_END, LABEL_VALID, SESSION_ID
from hft_forecast.ml.config import CVSpec
from hft_forecast.ml.horizons.h5m.shared.config import SHARED_SYMBOLS, BenchmarkConfig, CostSpec
from hft_forecast.ml.horizons.h5m.shared.dataset import (
    build_dataset,
    check_data,
    load_stock,
    session_grid,
)
from hft_forecast.ml.horizons.h5m.shared.labels import averaged_labels
from hft_forecast.ml.horizons.h5m.shared.metrics import (
    balanced_lift,
    evaluate,
    mean_t,
    non_overlapping,
)
from hft_forecast.ml.horizons.h5m.shared.run import feature_eligible, score, train

BASE = datetime(2024, 1, 2, 15, 0, tzinfo=UTC)


def cfg(**kwargs: object) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(
        {
            "purpose": "validation",
            "instruments": ["A", "B"],
            "start": "2024-01-02",
            "end": "2024-01-11",
            "label_price": "mid",
            "warmup_seconds": 0,
            "cooldown_seconds": 0,
            "costs": {"fees_bps": 0.4, "taxes_bps": 0.1, "source": "synthetic test scenario"},
            **kwargs,
        }
    )


def quotes_for_label() -> pl.DataFrame:
    mid = np.r_[999.0, 100 + np.arange(1, 76, dtype=float)]
    return pl.DataFrame(
        {
            "timestamp": [BASE + timedelta(seconds=5 * i) for i in range(76)],
            "instrument_id": ["A"] * 76,
            "bid": mid - 0.01,
            "ask": mid + 0.01,
            "mid": mid,
            "is_stale": [False] * 76,
        }
    )


def decision(close: int = 600) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [BASE],
            "instrument_id": ["A"],
            "session_id": [1],
            "seconds_since_open": [1800.0],
            "seconds_to_close": [float(close)],
            "session_close": [BASE + timedelta(seconds=close)],
            "f_known": [2.0],
        }
    )


def test_shared40_and_full_year_match_reference_file():
    path = Path("backend/hft_forecast/ml/horizons/h5m")
    actual = BenchmarkConfig.load(path / "config_shared_2024.yaml")
    assert actual.instruments == tuple((path / "symbols_shared40.txt").read_text().splitlines())
    assert actual.instruments == SHARED_SYMBOLS and len(actual.instruments) == 40
    assert actual.start == date(2024, 1, 1) and actual.end == date(2024, 12, 31)
    assert actual.label_price == "mid_twap" and actual.dead_zone_bps == 1
    assert actual.label_extent_seconds == 375


def test_official_universe_and_dates_cannot_silently_shrink():
    with pytest.raises(ValidationError, match="exact shared40"):
        BenchmarkConfig(instruments=("AAPL",))
    with pytest.raises(ValidationError, match="full calendar"):
        BenchmarkConfig(end=date(2024, 6, 28))


def test_window_is_strictly_forward_and_end_is_375_seconds():
    result = averaged_labels(decision(), quotes_for_label(), cfg()).row(0, named=True)
    assert result["label_start_mid"] == 108
    assert result["label_end_mid"] == 168
    assert result[FWD_LOGRET] == pytest.approx(np.log(168 / 108))
    assert result[LABEL_END] == BASE + timedelta(seconds=375)
    assert result[LABEL_VALID] and result["f_known"] == 2


@pytest.mark.parametrize("offset", [5, 40, 75, 305, 340, 375])
def test_missing_window_bar_invalidates_label_instead_of_shifting(offset):
    q = quotes_for_label().filter(pl.col("timestamp") != BASE + timedelta(seconds=offset))
    result = averaged_labels(decision(), q, cfg()).row(0, named=True)
    assert not result[LABEL_VALID] and result[FWD_LOGRET] is None


def test_gap_between_windows_does_not_change_their_endpoints():
    q = quotes_for_label().filter(pl.col("timestamp") != BASE + timedelta(seconds=150))
    assert averaged_labels(decision(), q, cfg())[LABEL_VALID][0]


def test_interior_stale_quote_is_detected_even_when_exit_is_fresh():
    q = quotes_for_label().with_columns(
        (pl.col("timestamp") == BASE + timedelta(seconds=35)).alias("is_stale")
    )
    assert not averaged_labels(decision(), q, cfg())[LABEL_VALID][0]
    assert averaged_labels(decision(), q, cfg(drop_stale_targets=False))[LABEL_VALID][0]


def test_close_boundary_uses_entire_last_averaging_window():
    assert averaged_labels(decision(375), quotes_for_label(), cfg())[LABEL_VALID][0]
    assert not averaged_labels(decision(374), quotes_for_label(), cfg())[LABEL_VALID][0]


def test_missing_twap_is_never_replaced_with_trade_vwap_or_snapshot():
    q = quotes_for_label().with_columns(pl.lit(100).alias("vwap"))
    with pytest.raises(ValueError, match="no snapshot/TWAP substitution"):
        averaged_labels(decision(), q, cfg(label_price="mid_twap"))


def test_twap_is_used_only_in_label_and_does_not_replace_features():
    q = quotes_for_label().with_columns((pl.col("mid") * 2).alias("mid_twap"))
    a = averaged_labels(decision(), q, cfg())
    b = averaged_labels(decision(), q, cfg(label_price="mid_twap"))
    assert a[FWD_LOGRET][0] == pytest.approx(b[FWD_LOGRET][0])
    assert b["label_start_mid"][0] == 216 and b["f_known"][0] == 2


def test_duplicate_quote_keys_are_rejected():
    q = quotes_for_label()
    with pytest.raises(ValueError, match="Duplicate"):
        averaged_labels(decision(), pl.concat([q, q.head(1)]), cfg())


def test_clock_sampling_does_not_move_when_a_bar_is_missing():
    frame = pl.DataFrame(
        {
            "seconds_since_open": [60, 300, 360, 600],
            "timestamp": [BASE + timedelta(seconds=i) for i in [60, 300, 360, 600]],
            "instrument_id": ["A"] * 4,
        }
    )
    assert non_overlapping(frame)["seconds_since_open"].to_list() == [300, 600]


def metric_frame() -> pl.DataFrame:
    rows = []
    for day in range(4):
        for t in range(0, 1200, 60):
            for stock in range(6):
                truth = (stock % 3) - 1
                ret = truth * (stock + 1) / 1e4
                rows.append(
                    {
                        "timestamp": BASE + timedelta(days=day, seconds=t),
                        "instrument_id": str(stock),
                        SESSION_ID: day,
                        "seconds_since_open": t,
                        "model": "test",
                        "y_hat_logret": ret,
                        FWD_LOGRET: ret,
                        DIRECTION: truth,
                        "p_down": float(truth == -1),
                        "p_flat": float(truth == 0),
                        "p_up": float(truth == 1),
                        "spread_bps": 2.0,
                    }
                )
    return pl.DataFrame(rows)


def test_balanced_accuracy_random_floor_and_missing_class():
    frame = metric_frame()
    assert balanced_lift(frame) == pytest.approx(2 / 3)
    assert np.isnan(balanced_lift(frame.filter(pl.col(DIRECTION) != 0)))


def test_full_spread_plus_every_roundtrip_charge_and_ratio():
    result, daily = evaluate(metric_frame(), cfg())
    row = result.row(0, named=True)
    assert row["roundtrip_cost_bps"] == 2.5  # neither half spread nor double full spread
    assert row["coverage_ratio"] == pytest.approx(row["gross_bps_top_decile"] / 2.5)
    assert row["n_rows_nonoverlap"] == 4 * 4 * 6 and daily.height == 4
    assert row["ic"] == pytest.approx(1)
    assert np.isnan(row["ic_t"])  # constant daily IC does not acquire a pooled-row t


def test_t_statistic_uses_days_and_drops_undefined_days():
    values = np.array([0.1, 0.2, 0.3, np.nan])
    assert mean_t(values) == pytest.approx(0.2 / (0.1 / np.sqrt(3)))


def test_unknown_fees_cannot_masquerade_as_all_in_costs():
    with pytest.raises(ValueError, match="Supply both"):
        CostSpec().additional_bps()
    with pytest.raises(ValidationError):
        CostSpec(fees_bps=-1)
    with pytest.raises(ValueError, match="source"):
        CostSpec(fees_bps=0, taxes_bps=0).additional_bps()


def test_fees_can_change_without_rebuilding_features_or_retraining():
    a = cfg()
    b = cfg(costs={"fees_bps": 1.0, "taxes_bps": 0.2, "source": "test"})
    assert a.dataset_fingerprint() == b.dataset_fingerprint()
    assert a.forecast_fingerprint() == b.forecast_fingerprint()
    assert a.fingerprint() != b.fingerprint()


def test_equal_row_counts_with_different_model_keys_are_rejected():
    a = metric_frame()
    b = a.with_columns(
        pl.lit("other").alias("model"),
        (pl.col("timestamp") + timedelta(seconds=60)).alias("timestamp"),
    )
    with pytest.raises(ValueError, match="identical prediction keys"):
        evaluate(pl.concat([a, b]), cfg())


def test_future_target_validity_does_not_determine_prediction_eligibility():
    frame = pl.DataFrame({"f_x": [1.0, 2.0, float("nan")], LABEL_VALID: [True, False, True]})
    assert feature_eligible(frame).height == 2


@pytest.mark.parametrize(
    "day,count", [(date(2024, 3, 8), 390), (date(2024, 3, 11), 390), (date(2024, 11, 29), 210)]
)
def test_exchange_grid_handles_dst_and_half_day(day, count):
    cal = TradingCalendar()
    start, close = cal.session_bounds(day)
    timestamps = np.arange(
        start + np.timedelta64(60, "s"), close + np.timedelta64(60, "s"), np.timedelta64(60, "s")
    )
    frame = pl.DataFrame({"timestamp": timestamps}).with_columns(
        pl.col("timestamp").dt.replace_time_zone("UTC")
    )
    assert session_grid(frame, 60, cal)[0] == {
        "date": str(day),
        "rows": count,
        "expected_rows": count,
        "complete_grid": True,
        "leading_missing_bars": 0,
    }


def test_native_opening_gap_is_distinguished_from_missing_interior_or_close():
    cal = TradingCalendar()
    start, close = cal.session_bounds(date(2024, 1, 2))
    step = np.timedelta64(5, "s")
    timestamps = np.arange(start + 3 * step, close + step, step)
    frame = pl.DataFrame({"timestamp": timestamps})
    assert session_grid(frame, 5, cal)[0]["leading_missing_bars"] == 2
    assert session_grid(frame.head(frame.height - 1), 5, cal)[0]["leading_missing_bars"] is None
    assert (
        session_grid(frame[[0, *range(2, frame.height)]], 5, cal)[0]["leading_missing_bars"] is None
    )


def synthetic_sources(root: Path, config: BenchmarkConfig) -> tuple[Path, Path]:
    minutes, fine = root / "minute", root / "fine"
    minutes.mkdir()
    fine.mkdir()
    cal = TradingCalendar()
    for k, symbol in enumerate(config.instruments):
        chunks = []
        rng = np.random.default_rng(100 + k)
        for day in cal.sessions(config.start, config.end):
            start, close = cal.session_bounds(day)
            ts = np.arange(
                start + np.timedelta64(5, "s"),
                close + np.timedelta64(5, "s"),
                np.timedelta64(5, "s"),
            )
            mid = 100 * np.exp(np.cumsum(rng.normal(0, 0.00005, len(ts))))
            chunk = pl.DataFrame(
                {
                    "timestamp": ts,
                    "instrument_id": symbol,
                    "bid": mid - 0.01,
                    "ask": mid + 0.01,
                    "mid": mid,
                    "mid_twap": mid,
                    "spread_bps": 0.02 / mid * 1e4,
                    "bid_size": np.full(len(ts), 200.0),
                    "ask_size": np.full(len(ts), 200.0),
                    "microprice": mid,
                    "n_quotes": np.ones(len(ts)),
                    "is_stale": np.zeros(len(ts)),
                }
            ).with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
            chunks.append(chunk)
        q = pl.concat(chunks)
        q.write_parquet(fine / f"{symbol}.parquet")
        q.filter(pl.col("timestamp").dt.second() == 0).write_parquet(minutes / f"{symbol}.parquet")
    return minutes, fine


def test_end_to_end_new_labels_training_and_metrics_preserve_provenance(tmp_path):
    c = cfg(
        cv=CVSpec(train_sessions=4, test_sessions=2, min_train_rows=100),
        models=[PluginRef(name="logit_ridge"), PluginRef(name="zero")],
    )
    minutes, fine = synthetic_sources(tmp_path, c)
    built, run = tmp_path / "built", tmp_path / "run"
    build_dataset(minutes, fine, c, built)
    train(built, c, run)
    pred = pl.read_parquet(run / "predictions.parquet")
    assert pred.filter(pl.col("training_label_end_max") >= pl.col("timestamp")).is_empty()
    assert (pred[LABEL_END] - pred["timestamp"]).dt.total_seconds().unique().to_list() == [375]
    metrics = pl.read_csv(run / "shared_metrics.csv")
    assert metrics.height == 2 and set(metrics["purpose"]) == {"validation"}
    with pytest.raises(ValueError, match="Preserve"):
        score(run / "predictions.parquet", c, run)
    changed = cfg(
        cv=c.cv, models=c.models, costs={"fees_bps": 1.0, "taxes_bps": 0.2, "source": "test"}
    )
    score(run / "predictions.parquet", changed, tmp_path / "rescore")


def test_training_needs_no_fee_schedule_or_future_labels_for_predictions(tmp_path):
    c = cfg(
        cv=CVSpec(train_sessions=4, test_sessions=4, min_train_rows=100),
        models=[PluginRef(name="logit_ridge")],
        costs=CostSpec(),
    )
    minutes, fine = synthetic_sources(tmp_path, c)
    # The first test session has usable quotes and features, but all its target
    # observations are stale. It must not disappear or pull a later session into training.
    test_day = TradingCalendar().sessions(c.start, c.end)[4]
    for symbol in c.instruments:
        path = fine / f"{symbol}.parquet"
        pl.read_parquet(path).with_columns(
            (pl.col("timestamp").dt.date() == test_day).cast(pl.Float64).alias("is_stale")
        ).write_parquet(path)
    built, run = tmp_path / "built", tmp_path / "run"
    build_dataset(minutes, fine, c, built)
    train(built, c, run)
    assert not (run / "shared_metrics.csv").exists()
    predictions = pl.read_parquet(run / "predictions.parquet")
    first_day = predictions.filter(pl.col("timestamp").dt.date() == test_day)
    assert first_day.height > 0 and not first_day[LABEL_VALID].any()
    assert not predictions.filter(pl.col("training_label_end_max") >= pl.col("timestamp")).height


def test_manifest_month_slices_do_not_read_cumulative_cache_twice(tmp_path):
    from hft_forecast.data.manifest import Manifest, ManifestEntry

    frame = pl.DataFrame(
        {"timestamp": [BASE, BASE + timedelta(days=31)], "instrument_id": ["A", "A"]}
    )
    p = tmp_path / "cache.parquet"
    frame.write_parquet(p)
    entries = [
        ManifestEntry(
            instrument="A", dataset="taq_nbbo_bars", start=start, end=end, rows=1, path=str(p)
        )
        for start, end in [("2024-01-01", "2024-01-31"), ("2024-02-01", "2024-02-29")]
    ]
    m = Manifest(name="test", source="wrds_taq", frequency="5s", entries=entries)
    m.save(tmp_path)
    assert load_stock(tmp_path / "test.yaml", "A", cfg(end="2024-02-29"), "5s").height == 2


def test_coverage_audit_reports_missing_stocks_instead_of_dropping_them(tmp_path):
    c = cfg(start="2024-01-02", end="2024-01-02")
    minute, fine = synthetic_sources(tmp_path, c)
    (fine / "B.parquet").unlink()
    rows = check_data(minute, fine, c, tmp_path / "audit.json")
    assert len(rows) == 4 and any(r.get("error") for r in rows)
    assert json.loads((tmp_path / "audit.json").read_text())["requested_names"] == 2


def test_daily_quote_exports_promote_integer_widths_without_losing_rows(tmp_path):
    source = tmp_path / "daily"
    source.mkdir()
    for i, dtype in enumerate([pl.Int32, pl.Int64]):
        pl.DataFrame(
            {
                "timestamp": [BASE + timedelta(days=i)],
                "instrument_id": ["A"],
                "n_quotes": pl.Series([1], dtype=dtype),
            }
        ).write_parquet(source / f"{i}.parquet")
    result = load_stock(source, "A", cfg(), "5s")
    assert result.height == 2 and result.schema["n_quotes"] == pl.Int64
