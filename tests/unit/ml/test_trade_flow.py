"""The trade-direction set: what each classification rule must equal, bar by bar.

The shared causality check runs on quote bars only, which carry no trade columns, so this
set is skipped there. These tests give it trades and pin the three rules down.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from hft_forecast.core import columns as C
from hft_forecast.core.errors import ConfigError
from hft_forecast.ml.base import SECONDS_SINCE_OPEN, SECONDS_TO_CLOSE, SESSION_ID
from hft_forecast.ml.features import FEATURE_SETS, check_feature_lookahead

STEP = 5
SESSION = 600


def _set(**params):
    return FEATURE_SETS.get("trade_flow").create({"windows": [2, 4], **params})


def _frame(bars: list[dict], sessions: int = 1, instrument: str = "AAA") -> pl.DataFrame:
    """One row per bar on a 5 s grid. Each dict gives mid, spread, vwap and volume."""
    rows = []
    start = datetime(2024, 1, 2, 14, 30)
    for day in range(sessions):
        for i, bar in enumerate(bars):
            since = (i + 1) * STEP
            volume = bar.get("volume", 100.0)
            rows.append(
                {
                    C.TIMESTAMP: start + timedelta(days=day, seconds=since),
                    C.INSTRUMENT: instrument,
                    C.MID: bar["mid"],
                    C.SPREAD: bar.get("spread", 0.02),
                    C.VOLUME: volume,
                    C.N_TRADES: 1.0 if volume else 0.0,
                    C.VWAP: bar.get("vwap"),
                    SESSION_ID: day,
                    SECONDS_SINCE_OPEN: float(since),
                    SECONDS_TO_CLOSE: float(SESSION - since),
                }
            )
    return pl.DataFrame(rows)


def test_a_bar_that_traded_at_the_offer_is_fully_buyer_initiated():
    # bar 0 quotes mid 100 with a 0.02 spread, so the offer is 100.01; bar 1 trades there
    frame = _frame([{"mid": 100.0}, {"mid": 100.0, "vwap": 100.01}])
    out = _set().compute(frame)
    assert out["f_trade_sign"][0] is None  # no prevailing quote at the session's first bar
    assert out["f_trade_sign"][1] == pytest.approx(1.0)


def test_a_bar_that_traded_at_the_midpoint_is_unclassified_by_the_quote_rule():
    frame = _frame([{"mid": 100.0}, {"mid": 100.0, "vwap": 100.0}])
    out = _set().compute(frame)
    assert out["f_trade_sign"][1] == pytest.approx(0.0)


def test_a_trade_beyond_the_quote_is_clipped_to_one():
    frame = _frame([{"mid": 100.0}, {"mid": 100.0, "vwap": 100.50}])
    out = _set().compute(frame)
    assert out["f_trade_sign"][1] == pytest.approx(1.0)


def test_a_bar_with_no_trade_is_zero_rather_than_null():
    frame = _frame(
        [
            {"mid": 100.0},
            {"mid": 100.0, "vwap": None, "volume": 0.0},
            {"mid": 100.0, "vwap": 100.01},
        ]
    )
    out = _set().compute(frame)
    assert out["f_trade_sign"][1] == pytest.approx(0.0)
    assert out["f_eff_spread_bps"][1] == pytest.approx(0.0)
    assert out["f_trade_sign_tick"][1] == pytest.approx(0.0)
    # the imbalance of a window holding that bar is still defined
    assert out["f_trade_imbalance_2"][1] is not None


def test_the_tick_rule_compares_the_last_two_prices_a_trade_happened_at():
    # bar 1 trades at 100.00, bar 2 has no trade, bar 3 trades higher: an uptick
    frame = _frame(
        [
            {"mid": 100.0},
            {"mid": 100.0, "vwap": 100.0},
            {"mid": 100.0, "vwap": None, "volume": 0.0},
            {"mid": 100.0, "vwap": 100.004},
        ]
    )
    out = _set().compute(frame)
    assert out["f_trade_sign_tick"][3] == pytest.approx(1.0)
    # the quote rule puts that same bar inside the spread, well short of the offer
    assert 0.0 < out["f_trade_sign"][3] < 1.0


def test_the_emo_rule_takes_the_tick_rule_inside_the_spread():
    frame = _frame(
        [
            {"mid": 100.0},
            {"mid": 100.0, "vwap": 100.0},
            {"mid": 100.0, "vwap": 100.004},  # inside the spread, after an uptick
            {"mid": 100.0, "vwap": 100.01},  # at the offer
        ]
    )
    out = _set().compute(frame)
    assert out["f_trade_sign_emo"][2] == pytest.approx(out["f_trade_sign_tick"][2])
    assert out["f_trade_sign_emo"][3] == pytest.approx(out["f_trade_sign"][3])


def test_the_since_open_imbalance_is_the_cumulative_signed_share():
    frame = _frame(
        [
            {"mid": 100.0},
            {"mid": 100.0, "vwap": 100.01, "volume": 100.0},  # +100
            {"mid": 100.0, "vwap": 99.99, "volume": 300.0},  # -300
        ]
    )
    out = _set().compute(frame)
    # the first bar contributes no signed volume and 100 shares of gross volume
    assert out["f_trade_imbalance_since_open"][2] == pytest.approx(-200.0 / 500.0, rel=1e-6)


def test_the_since_open_window_restarts_each_session():
    frame = _frame([{"mid": 100.0}, {"mid": 100.0, "vwap": 100.01}], sessions=2)
    out = _set().compute(frame)
    assert out["f_trade_imbalance_since_open"][1] == pytest.approx(
        out["f_trade_imbalance_since_open"][3]
    )


def test_the_set_is_causal_over_several_sessions():
    rng = np.random.default_rng(7)
    bars = [
        {"mid": m, "vwap": m + rng.normal(0, 0.005), "volume": float(rng.integers(0, 500))}
        for m in 100.0 + np.cumsum(rng.normal(0, 0.01, 40))
    ]
    check_feature_lookahead(_set(), _frame(bars, sessions=3))


def test_row_order_is_preserved():
    frame = _frame([{"mid": 100.0 + i * 0.01, "vwap": 100.0 + i * 0.01} for i in range(20)])
    out = _set().compute(frame)
    assert out[C.TIMESTAMP].to_list() == frame[C.TIMESTAMP].to_list()


def test_it_says_so_when_the_trade_bars_were_not_joined():
    frame = _frame([{"mid": 100.0}]).drop(C.VWAP)
    with pytest.raises(ConfigError, match="trade flow"):
        _set().compute(frame)


def test_the_intensity_columns_can_be_turned_off():
    frame = _frame([{"mid": 100.0}, {"mid": 100.0, "vwap": 100.01}])
    off = {c for c in _set(intensity=False).compute(frame).columns if c.startswith("f_")}
    on = {c for c in _set(intensity=True).compute(frame).columns if c.startswith("f_")}
    assert on - off == {
        "f_log_volume",
        "f_log_trades",
        "f_log_trade_size",
        "f_eff_spread_bps",
        "f_signed_volume_norm",
        "f_volume_surprise",
    }
    # the direction rules and the imbalances are not part of that group
    assert "f_trade_sign" in off and "f_trade_imbalance_2" in off
