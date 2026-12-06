"""The trade-level flow sets: values bar by bar, causality, and a clear error without the bars.

The shared causality check runs on quote bars only, which carry no signed columns, so these
sets are skipped there and checked here instead.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from hft_forecast.core import columns as C
from hft_forecast.core.errors import ConfigError
from hft_forecast.data.sources.wrds_taq import SIGNED_FIELDS, SPLIT_FIELDS
from hft_forecast.ml.base import SECONDS_SINCE_OPEN, SECONDS_TO_CLOSE, SESSION_ID
from hft_forecast.ml.features import FEATURE_SETS, check_feature_lookahead

STEP = 5
SESSION = 600


def _frame(bars: list[dict], sessions: int = 1) -> pl.DataFrame:
    """One row per 5 s bar; unspecified signed columns are zero."""
    rows = []
    start = datetime(2024, 1, 2, 14, 30)
    for day in range(sessions):
        for i, bar in enumerate(bars):
            since = (i + 1) * STEP
            row = dict.fromkeys((*SIGNED_FIELDS, *SPLIT_FIELDS), 0.0)
            row |= {
                C.TIMESTAMP: start + timedelta(days=day, seconds=since),
                C.INSTRUMENT: "AAA",
                C.VOLUME: 0.0,
                SESSION_ID: day,
                SECONDS_SINCE_OPEN: float(since),
                SECONDS_TO_CLOSE: float(SESSION - since),
            }
            rows.append(row | bar)
    return pl.DataFrame(rows)


def _signed(**params):
    return FEATURE_SETS.get("trade_flow_signed").create({"windows": [2], **params})


def _split(**params):
    return FEATURE_SETS.get("flow_split").create({"windows": [2], "retail_windows": [2], **params})


def test_the_bar_sign_is_the_signed_share_of_its_volume():
    frame = _frame([{C.VOLUME: 400.0, "lr_buy_volume": 300.0, "lr_sell_volume": 100.0}])
    out = _signed().compute(frame)
    assert out["f_tl_sign_lr"][0] == pytest.approx(0.5)


def test_a_bar_without_trades_is_no_pressure_rather_than_missing():
    frame = _frame([{C.VOLUME: 0.0}])
    out = _signed().compute(frame)
    assert out["f_tl_sign_lr"][0] == 0.0
    assert out["f_tl_imb_lr_2"][0] == 0.0


def test_the_window_imbalance_sums_signed_over_gross():
    frame = _frame(
        [
            {C.VOLUME: 100.0, "lr_buy_volume": 100.0},
            {C.VOLUME: 300.0, "lr_sell_volume": 300.0},
            {C.VOLUME: 100.0, "lr_buy_volume": 100.0},
        ]
    )
    out = _signed().compute(frame)
    assert out["f_tl_imb_lr_2"].to_list() == pytest.approx([1.0, -0.5, -0.5])
    assert out["f_tl_imb_lr_open"][2] == pytest.approx(-100.0 / 500.0)


def test_retail_imbalance_uses_only_the_sub_penny_prints():
    frame = _frame(
        [
            {
                C.VOLUME: 1000.0,
                "retail_buy_volume": 30.0,
                "retail_sell_volume": 10.0,
                "offex_volume": 400.0,
            }
        ]
    )
    out = _split().compute(frame)
    assert out["f_retail_imb_2"][0] == pytest.approx(0.5)
    assert out["f_retail_share_2"][0] == pytest.approx(0.04)
    assert out["f_seg_share_offex_2"][0] == pytest.approx(0.4)


@pytest.mark.parametrize("make", [_signed, _split])
def test_the_sets_are_causal_over_several_sessions(make):
    rng = np.random.default_rng(3)
    bars = []
    for _ in range(40):
        buy, sell = (float(x) for x in rng.integers(0, 300, 2))
        bars.append(
            {
                C.VOLUME: buy + sell,
                **{f"{r}_buy_volume": buy for r in ("lr", "emo", "quote", "tick")},
                **{f"{r}_sell_volume": sell for r in ("lr", "emo", "quote", "tick")},
                "lr_buy_trades": buy // 10,
                "lr_sell_trades": sell // 10,
                "offex_buy_volume": buy / 2,
                "offex_sell_volume": sell / 2,
                "offex_volume": (buy + sell) / 2,
                "retail_buy_volume": buy / 5,
                "retail_sell_volume": sell / 5,
            }
        )
    check_feature_lookahead(make(), _frame(bars, sessions=3))


def test_they_say_so_when_the_signed_bars_were_not_joined():
    frame = _frame([{C.VOLUME: 1.0}]).drop("lr_buy_volume", "retail_buy_volume")
    with pytest.raises(ConfigError, match="signed trade flow"):
        _signed().compute(frame)
    with pytest.raises(ConfigError, match="flow split"):
        _split().compute(frame)
