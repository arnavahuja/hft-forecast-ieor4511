"""The gated economic test: the configs must say "only trade when the edge beats the spread"."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from hft_forecast.core.run_config import DataSpec, RebalanceRule
from hft_forecast.core.types import Frequency
from hft_forecast.ml.base import H1M
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.sizing import gated_per_name_configs

PREDICTIONS = Path("data/runs/abc/predictions.parquet")


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment="h1m",
        horizon=H1M,
        data=DataSpec(
            source="wrds_taq",
            dataset="taq_nbbo_bars",
            instruments=["AAPL", "GS"],
            start=date(2024, 1, 2),
            end=date(2024, 1, 31),
            frequency=Frequency.S5,
        ),
    )


def test_one_backtest_per_name():
    configs = gated_per_name_configs(_config(), PREDICTIONS, "m@1.0.0")
    assert [c.data.instruments for c in configs] == [["AAPL"], ["GS"]]


def test_the_strategy_trades_on_the_return_against_the_half_spread():
    (config,) = gated_per_name_configs(
        _config(), PREDICTIONS, "m@1.0.0", spread_multiple=2.0, instruments=["AAPL"]
    )
    params = config.strategy.params
    assert params["mode"] == "return"
    assert params["spread_multiple"] == 2.0
    # the whole point: one position at a time, not twelve averaged down to a sixth of size
    assert params["overlap"] == "replace"
    assert params["hold_bars"] == H1M.steps


def test_it_decides_at_the_bar_end_and_trades_at_the_next_one():
    (config,) = gated_per_name_configs(_config(), PREDICTIONS, "m@1.0.0", instruments=["AAPL"])
    assert config.execution.lag_bars == 1
    assert config.execution.rebalance is RebalanceRule.ON_CHANGE


def test_the_run_is_tagged_as_gated_so_it_can_be_told_apart():
    (config,) = gated_per_name_configs(_config(), PREDICTIONS, "m@1.0.0", instruments=["AAPL"])
    assert "gated" in config.tags
    assert "gated" in config.name


def test_a_negative_multiple_is_refused():
    with pytest.raises(ValueError, match="spread_multiple"):
        gated_per_name_configs(_config(), PREDICTIONS, "m@1.0.0", spread_multiple=-1.0)


def test_an_unknown_cost_variant_is_refused():
    with pytest.raises(KeyError, match="nonsense"):
        gated_per_name_configs(_config(), PREDICTIONS, "m@1.0.0", variant="nonsense")
