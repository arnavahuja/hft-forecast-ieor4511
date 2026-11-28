"""Buyer- versus seller-initiated trades, inferred from bars (Lee and Ready, 1991).

The quote features say what the book looks like; this set says who is hitting it. Lee and
Ready classify a trade as buyer-initiated when it prints above the prevailing midpoint and
seller-initiated when it prints below, falling back to the tick rule at the midpoint. Ellis,
Michaely and O'Hara (2000) report that on Nasdaq the quote rule is accurate at the quoted
prices and the tick rule is better inside them, which is the ``emo`` variant here.

**This is bar-level classification, not trade-level.** A 5 s bar carries the volume, the
trade count and the volume-weighted trade price, so the direction of a bar is a *share* of
its volume, not a label on each print: ``(vwap - mid) / (spread / 2)`` clipped to +/-1 reads
as "the bar's trades happened this far up the spread", which is one for a bar that lifted
the offer throughout and zero for a bar that traded at the midpoint. It cannot resolve two
offsetting trades inside one bar, and it cannot do what Jurkatis (2022) does: that needs
each print with the quote prevailing at it, which the aggregation has already thrown away.

The prevailing quote is the *previous* bar's, never this bar's. A bar's bid and ask are
stamped at its end, after its own trades moved them, so classifying against them would
measure the quote's reaction to the flow rather than the flow.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final

import polars as pl
from pydantic import Field

from hft_forecast.core import columns as C
from hft_forecast.core.params import PluginParams
from hft_forecast.ml.base import BPS, FeatureSet, require_columns
from hft_forecast.ml.features.registry import register_feature_set, session_group

DEFAULT_WINDOWS: Final = (12, 60, 360)
"""1 min, 5 min and 30 min of a 5 s grid: all longer than the 1 min horizon, which is the
point of summarising past flow at all."""

EPS: Final = 1e-12
SIGNED: Final = "_signed_volume"


class TradeFlowParams(PluginParams):
    """Aggregation windows, in bars.

    Counted in bars, so they mean different things on different grids. A window shorter than
    the forecast horizon summarises less history than the thing it predicts, which is the
    mistake this set exists to avoid.
    """

    windows: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: list(DEFAULT_WINDOWS),
        description="Bars to aggregate the signed volume over; one imbalance per window",
    )
    since_open: bool = Field(
        default=True,
        description="Also aggregate the flow from the session open (an expanding window)",
    )
    intensity: bool = Field(
        default=True,
        description="Add the how-much columns (volume, trade count, trade size, effective "
        "spread, scaled signed volume). All of them ranked at |IC| < 0.006 over 800 "
        "h1m blocks, so that group turns them off",
    )


@register_feature_set(name="trade_flow", version="1.0.0")
class TradeFlow(FeatureSet):
    """Trade direction by the quote, tick and EMO rules, and the flow it adds up to."""

    Params = TradeFlowParams
    params: TradeFlowParams
    lookback_bars: ClassVar[int] = max(DEFAULT_WINDOWS)
    requires: ClassVar[tuple[str, ...]] = (
        C.MID,
        C.SPREAD,
        C.VOLUME,
        C.N_TRADES,
        C.VWAP,
    )

    def compute(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add the ``f_*`` columns.

        Raises:
            ConfigError: If the frame carries no trade columns (join the trade bars first;
                :func:`~hft_forecast.ml.datasets.with_trade_bars` does it).
        """
        require_columns(frame, self.requires, "trade flow features")
        group = session_group()
        volume = pl.col(C.VOLUME)
        traded = volume > 0
        prev_mid = pl.col(C.MID).shift(1).over(group)
        half_spread = pl.col(C.SPREAD).shift(1).over(group) / 2.0

        # the quote rule, as a share of the bar's volume rather than a label on one print
        quote_rule = (
            pl.when(traded)
            .then(((pl.col(C.VWAP) - prev_mid) / (half_spread + EPS)).clip(-1.0, 1.0))
            .otherwise(0.0)
        )
        # the tick rule needs the last price a trade actually happened at, which may be
        # several bars back in a thin name; forward filling looks backwards only
        last_vwap = pl.col(C.VWAP).forward_fill().over(group)
        tick_rule = (
            pl.when(traded)
            .then((last_vwap - last_vwap.shift(1).over(group)).sign().fill_null(0.0))
            .otherwise(0.0)
        )
        # Ellis, Michaely and O'Hara (2000): the quote rule at the quotes, the tick rule
        # inside them. |quote_rule| == 1 is the bar whose vwap sat at or beyond a quote.
        at_the_quotes = quote_rule.abs() >= 1.0 - EPS
        emo_rule = pl.when(at_the_quotes).then(quote_rule).otherwise(tick_rule)

        intensity = (
            [
                volume.log1p().alias("f_log_volume"),
                pl.col(C.N_TRADES).log1p().alias("f_log_trades"),
                (volume / (pl.col(C.N_TRADES) + EPS)).log1p().alias("f_log_trade_size"),
                # what the flow paid to cross, in bps: the effective spread of the bar
                pl.when(traded)
                .then((pl.col(C.VWAP) - prev_mid).abs() / prev_mid * 2.0 * BPS)
                .otherwise(0.0)
                .alias("f_eff_spread_bps"),
            ]
            if self.params.intensity
            else []
        )
        out = frame.with_columns(
            quote_rule.alias("f_trade_sign"),
            tick_rule.alias("f_trade_sign_tick"),
            emo_rule.alias("f_trade_sign_emo"),
            # the signed volume the aggregates are built from: nulls only at the first bar
            # of a session, where there is no prevailing quote
            (quote_rule * volume).alias(SIGNED),
            *intensity,
        )

        longest = max(self.params.windows)
        features = [
            *(
                self._imbalance(window, group).alias(f"f_trade_imbalance_{window}")
                for window in self.params.windows
            ),
        ]
        if self.params.intensity:
            features += [
                # the flow's size, not only its direction, scaled by the volume normally
                # seen over the same window so it compares across names and across the day
                (
                    pl.col(SIGNED).rolling_sum(longest, min_samples=1).over(group)
                    / (volume.rolling_mean(longest, min_samples=1).over(group) * longest + EPS)
                ).alias("f_signed_volume_norm"),
                # min_samples=1 makes this the trailing mean so far rather than null for the
                # first half hour of every session
                (
                    volume.log1p() - volume.log1p().rolling_mean(longest, min_samples=1).over(group)
                ).alias("f_volume_surprise"),
            ]
        if self.params.since_open:
            signed = pl.col(SIGNED).fill_null(0.0).cum_sum().over(group)
            features += [
                (signed / (volume.cum_sum().over(group) + EPS)).alias(
                    "f_trade_imbalance_since_open"
                ),
            ]
        return out.with_columns(features).drop(SIGNED)

    def _imbalance(self, window: int, group: list[str]) -> pl.Expr:
        """Signed volume over gross volume: the buyer-initiated tilt of the last ``window``.

        Zero, not null, for a window with no trade in it: no trades is no pressure, and a
        null would cost the row for every thin name.
        """
        signed = pl.col(SIGNED).rolling_sum(window, min_samples=1).over(group)
        gross = pl.col(C.VOLUME).rolling_sum(window, min_samples=1).over(group)
        return signed.fill_null(0.0) / (gross + EPS)
