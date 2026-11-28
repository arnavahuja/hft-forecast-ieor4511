"""Backtest configs that decline to trade when the forecast is smaller than the spread.

The economic test of :mod:`~hft_forecast.ml.economic` takes full size on the *sign* of every
bar's forecast and averages the overlapping positions, which is the right way to measure
whether a forecast has information. It is not a way to trade one: at 5 s bars and a 60 s
horizon it re-strikes the position twelve times per holding period and pays the quoted
spread far more often than the edge can cover, which is where the net Sharpe of around -100
comes from while the gross return is positive.

This module builds the same backtests with two changes, both of them existing
``prediction_signal`` parameters rather than new machinery:

* ``mode="return"`` with ``spread_multiple=k`` goes flat unless the predicted return exceeds
  ``k`` times the half spread, so a bar whose edge cannot pay for the crossing is not traded;
* ``overlap="replace"`` holds one position instead of averaging twelve, so a signal that
  repeats itself costs nothing and gross exposure is 1 rather than 0.16.

``ml/economic.py`` is frozen shared code, so this sits beside it. The forecasts are the same
ones; only the sizing differs, which is the point of the comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from hft_forecast.core.run_config import (
    BacktestConfig,
    ExecutionSpec,
    PluginRef,
    RebalanceRule,
)
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.economic import COST_VARIANTS, PRIMARY_VARIANT

DEFAULT_SPREAD_MULTIPLE: Final = 1.0
"""Trade only when the forecast beats a full half spread.

One half spread is what a marketable order actually pays to get in, and it has to be paid
again to get out, so this is still optimistic. The measured gross edge clears it in five of
the twenty names, which is the hypothesis this setting tests.
"""

REPLACE: Final = "replace"


def gated_per_name_configs(
    config: ExperimentConfig,
    predictions: Path,
    model: str,
    variant: str = PRIMARY_VARIANT,
    spread_multiple: float = DEFAULT_SPREAD_MULTIPLE,
    overlap: str = REPLACE,
    instruments: list[str] | None = None,
) -> list[BacktestConfig]:
    """One single-instrument backtest per name, trading only when the edge beats the spread.

    Raises:
        KeyError: If ``variant`` is not one of
            :data:`~hft_forecast.ml.economic.COST_VARIANTS`.
        ValueError: If ``spread_multiple`` is negative.
    """
    if spread_multiple < 0:
        raise ValueError("spread_multiple must not be negative")
    if variant not in COST_VARIANTS:
        raise KeyError(f"Unknown cost variant '{variant}'; expected {sorted(COST_VARIANTS)}")
    slippage = COST_VARIANTS[variant]
    strategy = PluginRef(
        name="prediction_signal",
        params={
            "predictions_path": str(predictions),
            "model": model,
            "mode": "return",
            "spread_multiple": spread_multiple,
            "hold_bars": config.horizon.steps,
            "overlap": overlap,
        },
    )
    return [
        BacktestConfig(
            name=f"{config.experiment} {model} {instrument} {variant} gated x{spread_multiple:g}",
            data=config.data.model_copy(update={"instruments": [instrument]}),
            strategy=strategy,
            # same as the ungated test: decide at the bar end, trade at the next one
            execution=ExecutionSpec(lag_bars=1, rebalance=RebalanceRule.ON_CHANGE, calendar="XNYS"),
            slippage=slippage,
            experiment=config.experiment,
            tags=["ml", "economic", config.horizon.name, model, variant, "gated"],
            seed=config.seed,
        )
        for instrument in (instruments or config.data.instruments)
    ]
