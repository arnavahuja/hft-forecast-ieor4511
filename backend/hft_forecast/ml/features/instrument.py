"""The instrument's own identity, as one constant column.

Not a predictor: nothing about a ticker forecasts its next minute. It exists so a model can
*condition* on which name a row belongs to — a stock embedding and a per-name output head,
which is what the China L2 group's sequence models use and ours did not.

``Forecaster.fit`` is handed a plain design matrix with no instrument column, and that
interface is frozen, so identity travels as a named feature the way session identity already
travels as ``f_seconds_since_open`` (see ``torch_seq.session_windows``). A model that wants
it looks it up by name and takes it out of its own inputs; a model that does not want it
should not have this set in its config, because a linear model would read the code as a
number and fit a slope to it.

The value is a stable hash of the ticker, not an index into the config's instrument list: a
feature set sees one instrument at a time and so cannot know the list. Consumers map the
codes they see in training to 0..k-1 themselves.
"""

from __future__ import annotations

from typing import ClassVar, Final

import polars as pl

from hft_forecast.core import columns as C
from hft_forecast.ml.base import FeatureSet, require_columns
from hft_forecast.ml.features.registry import register_feature_set

CODE: Final = "f_instrument_code"
MODULUS: Final = 1_000_000
"""Keeps the hash exactly representable in float32 (24-bit mantissa, so up to 16.7 M), since
the dataset stores every feature as float32."""


@register_feature_set(name="instrument", version="1.0.0")
class Instrument(FeatureSet):
    """A stable per-name code, for models that condition on the instrument."""

    requires: ClassVar[tuple[str, ...]] = (C.INSTRUMENT,)

    def compute(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add :data:`CODE`, constant within an instrument and the same on every run."""
        require_columns(frame, self.requires, "instrument")
        return frame.with_columns(
            (pl.col(C.INSTRUMENT).hash(seed=0) % MODULUS).cast(pl.Float64).alias(CODE)
        )
