"""Order flow from trades signed one by one on WRDS, not inferred from bars.

``trade_flow`` has to classify a whole 5 s bar from its volume-weighted price, because that is
all a trade bar carries. ``hftf data pull-taq --signed`` signs every print against the NBBO in
force just before it (quote, tick, Lee and Ready 1991, Ellis, Michaely and O'Hara 2000) and
sums buyer- and seller-initiated volume per bar; ``--split`` further splits the Lee-Ready
volume by venue and size and adds the sub-penny retail rule of Boehmer, Jones, Zhang and
Zhang (2021). These sets turn those bars into features. They need the signed bars joined onto
the quote bars, which :func:`~hft_forecast.ml.datasets.build_dataset` does when a set asks
for their columns.

On the 2024 50-name panel, replacing ``trade_flow`` with ``trade_flow_signed`` lifts the
September to December linear IC from 0.1472 to 0.1506, better on 79 of 84 days
(``ml/horizons/h1m/signed_flow``).
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final

import polars as pl
from pydantic import Field

from hft_forecast.core import columns as C
from hft_forecast.core.params import PluginParams
from hft_forecast.ml.base import FeatureSet, require_columns
from hft_forecast.ml.features.registry import register_feature_set, session_group

EPS: Final = 1e-12
RULES: Final = ("lr", "emo", "quote", "tick")
SEGMENTS: Final = ("offex", "lit", "oddlot", "block")


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """Signed over gross; zero when nothing traded (no trades is no pressure, not missing)."""
    return pl.when(den > 0).then(num / (den + EPS)).otherwise(0.0)


def _rolling(expr: pl.Expr, window: int, group: list[str]) -> pl.Expr:
    return expr.rolling_sum(window, min_samples=1).over(group)


class SignedFlowParams(PluginParams):
    """Windows in bars, as in ``trade_flow``."""

    windows: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [12],
        description="Bars to sum the signed volume over; one imbalance per window and rule",
    )
    since_open: bool = Field(default=True, description="Also the imbalance since the open")
    count_imbalance: bool = Field(
        default=True, description="Lee-Ready imbalance of trade counts as well as volume"
    )


@register_feature_set(name="trade_flow_signed", version="1.0.0")
class TradeFlowSigned(FeatureSet):
    """Per-bar sign and windowed imbalance of the trade-level signed volume, for each rule."""

    Params = SignedFlowParams
    params: SignedFlowParams
    lookback_bars: ClassVar[int] = 12
    requires: ClassVar[tuple[str, ...]] = (
        C.VOLUME,
        *(f"{r}_{s}_volume" for r in RULES for s in ("buy", "sell")),
        "lr_buy_trades",
        "lr_sell_trades",
    )

    def compute(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add the ``f_tl_*`` columns.

        Raises:
            ConfigError: If the signed bars were not joined (pull with ``--signed``).
        """
        require_columns(frame, self.requires, "signed trade flow features")
        group = session_group()
        volume = pl.col(C.VOLUME)
        features = []
        for rule in RULES:
            signed = pl.col(f"{rule}_buy_volume") - pl.col(f"{rule}_sell_volume")
            features.append(_ratio(signed, volume).alias(f"f_tl_sign_{rule}"))
            features += [
                _ratio(_rolling(signed, w, group), _rolling(volume, w, group)).alias(
                    f"f_tl_imb_{rule}_{w}"
                )
                for w in self.params.windows
            ]
            if self.params.since_open:
                features.append(
                    _ratio(signed.cum_sum().over(group), volume.cum_sum().over(group)).alias(
                        f"f_tl_imb_{rule}_open"
                    )
                )
        if self.params.count_imbalance:
            buys, sells = pl.col("lr_buy_trades"), pl.col("lr_sell_trades")
            features += [
                _ratio(_rolling(buys - sells, w, group), _rolling(buys + sells, w, group)).alias(
                    f"f_tl_count_imb_lr_{w}"
                )
                for w in self.params.windows
            ]
        return frame.with_columns(features)


class FlowSplitParams(PluginParams):
    """Windows in bars for the segment and retail imbalances."""

    windows: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [12, 60],
        description="Bars to sum over; one imbalance per window and segment",
    )
    retail_windows: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: [12, 60, 360],
        description="Retail flow is sparse in a 5 s bar, so it also gets longer windows",
    )
    since_open: bool = Field(default=True, description="Retail imbalance since the open")


@register_feature_set(name="flow_split", version="1.0.0")
class FlowSplit(FeatureSet):
    """Who is trading: Lee-Ready imbalance by venue and trade size, and sub-penny retail flow."""

    Params = FlowSplitParams
    params: FlowSplitParams
    lookback_bars: ClassVar[int] = 360
    requires: ClassVar[tuple[str, ...]] = (
        C.VOLUME,
        *(f"{g}_{k}" for g in SEGMENTS for k in ("buy_volume", "sell_volume", "volume")),
        "retail_buy_volume",
        "retail_sell_volume",
    )

    def compute(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add the ``f_seg_*`` and ``f_retail_*`` columns.

        Raises:
            ConfigError: If the split bars were not joined (pull with ``--split``).
        """
        require_columns(frame, self.requires, "flow split features")
        group = session_group()
        volume = pl.col(C.VOLUME)
        features = []
        for seg in SEGMENTS:
            signed = pl.col(f"{seg}_buy_volume") - pl.col(f"{seg}_sell_volume")
            gross = pl.col(f"{seg}_volume")
            for w in self.params.windows:
                features.append(
                    _ratio(_rolling(signed, w, group), _rolling(gross, w, group)).alias(
                        f"f_seg_imb_{seg}_{w}"
                    )
                )
        for w in self.params.windows:
            # how much of the volume printed off-exchange: a busy dark tape is a retail tape
            offex = _rolling(pl.col("offex_volume"), w, group)
            features.append(
                _ratio(offex, _rolling(volume, w, group)).alias(f"f_seg_share_offex_{w}")
            )
        buys, sells = pl.col("retail_buy_volume"), pl.col("retail_sell_volume")
        for w in self.params.retail_windows:
            features += [
                _ratio(_rolling(buys - sells, w, group), _rolling(buys + sells, w, group)).alias(
                    f"f_retail_imb_{w}"
                ),
                _ratio(_rolling(buys + sells, w, group), _rolling(volume, w, group)).alias(
                    f"f_retail_share_{w}"
                ),
            ]
        if self.params.since_open:
            features.append(
                _ratio(
                    (buys - sells).cum_sum().over(group), (buys + sells).cum_sum().over(group)
                ).alias("f_retail_imb_open")
            )
        return frame.with_columns(features)
