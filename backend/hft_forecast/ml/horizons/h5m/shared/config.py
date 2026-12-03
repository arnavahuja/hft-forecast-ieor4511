"""Versioned benchmark settings, independent of historical h5m trial hashes."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hft_forecast.core.run_config import PluginRef
from hft_forecast.ml.base import H5M, HorizonSpec
from hft_forecast.ml.config import CVSpec

REFERENCE_COMMIT = "590894035f6dd71e41e15e5c11031c4f89f77d0c"
SHARED_SYMBOLS = (
    "AAPL",
    "AMZN",
    "GOOG",
    "XOM",
    "JPM",
    "MSFT",
    "PG",
    "CVX",
    "JNJ",
    "MRK",
    "KO",
    "WMT",
    "TSLA",
    "WFC",
    "AMD",
    "PEP",
    "CSCO",
    "VZ",
    "BAC",
    "LLY",
    "COST",
    "UNH",
    "ABBV",
    "V",
    "INTC",
    "HD",
    "META",
    "PFE",
    "KMI",
    "T",
    "F",
    "NFLX",
    "ADBE",
    "CRM",
    "ORCL",
    "QCOM",
    "AMGN",
    "TMO",
    "MS",
    "DIS",
)


class CostSpec(BaseModel):
    """Round-trip fees and taxes must be supplied, not silently assumed absent."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    fees_bps: float | None = Field(None, ge=0, allow_inf_nan=False)
    taxes_bps: float | None = Field(None, ge=0, allow_inf_nan=False)
    source: str = "Unspecified; supply applicable all-in round-trip rates."

    def additional_bps(self) -> float:
        """Return all extra round-trip charges, refusing an incomplete cost definition."""
        if self.fees_bps is None or self.taxes_bps is None:
            raise ValueError(
                "Supply both round-trip fees_bps and taxes_bps; explicit zero is allowed"
            )
        if not self.source.strip() or self.source.startswith("Unspecified"):
            raise ValueError("Record the fee/tax source or the explicit zero-cost scenario")
        return self.fees_bps + self.taxes_bps


class BenchmarkConfig(BaseModel):
    """Five-minute features remain on minute bars; labels use genuine five-second quotes."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    protocol: Literal["h5m-shared-2024-v1"] = "h5m-shared-2024-v1"
    purpose: Literal["benchmark", "validation"] = "benchmark"
    instruments: tuple[str, ...] = SHARED_SYMBOLS
    start: date = date(2024, 1, 1)
    end: date = date(2024, 12, 31)
    horizon: HorizonSpec = H5M
    label_grid_seconds: Literal[5] = 5
    label_window_seconds: Literal[75] = 75
    label_price: Literal["mid", "mid_twap"] = "mid_twap"
    dead_zone_bps: float = Field(1.0, ge=0, allow_inf_nan=False)
    warmup_seconds: int = Field(60, ge=0)
    cooldown_seconds: int = Field(60, ge=0)
    drop_stale_targets: bool = True
    features: list[PluginRef] = Field(
        default_factory=lambda: [
            PluginRef(name="basic", params={"vol_windows": [15, 30]}),
        ]
    )
    models: list[PluginRef] = Field(
        default_factory=lambda: [
            PluginRef(name="logit_ridge"),
            PluginRef(name="last_sign", params={"column": "f_logret_5"}),
            PluginRef(name="zero"),
        ]
    )
    cv: CVSpec = CVSpec(min_train_rows=20_000)
    costs: CostSpec = CostSpec()
    seed: int = 42

    @model_validator(mode="after")
    def coherent(self) -> BenchmarkConfig:
        """Reject ambiguous horizons and silently reduced official universes/date ranges."""
        if self.horizon.seconds != 300 or self.horizon.grid.seconds != 60:
            raise ValueError("The h5m benchmark needs a 300s horizon and minute feature grid")
        if self.start > self.end or len(set(self.instruments)) != len(self.instruments):
            raise ValueError("Invalid dates or duplicate instruments")
        if not self.instruments or not self.models or not self.features:
            raise ValueError("Instruments, models and features must be nonempty")
        if len({ref.name for ref in self.models}) != len(self.models):
            raise ValueError("Model names must be unique")
        if self.purpose == "benchmark" and (
            self.instruments != SHARED_SYMBOLS
            or self.start != date(2024, 1, 1)
            or self.end != date(2024, 12, 31)
        ):
            raise ValueError(
                "Benchmark requires the exact shared40 universe and full calendar 2024"
            )
        if any(ref.name == "h5m_gru" for ref in self.models) and not any(
            ref.name == "h5m_seq" for ref in self.features
        ):
            raise ValueError(
                "h5m_gru needs h5m_seq; do not silently run a GRU without its sequence"
            )
        return self

    @property
    def label_extent_seconds(self) -> int:
        """Last future observation used by either averaging window."""
        return self.horizon.seconds + self.label_window_seconds

    def fingerprint(self) -> str:
        """Hash data, features, labels, training and explicit cost assumptions together."""
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def dataset_fingerprint(self) -> str:
        """Fees and model choices do not require rebuilding identical features and labels."""
        payload = self.model_dump(mode="json", exclude={"models", "costs", "cv", "seed"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def forecast_fingerprint(self) -> str:
        """Cost scenarios can rescore the same forecasts without retraining them."""
        payload = self.model_dump(mode="json", exclude={"costs"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def load(cls, path: Path) -> BenchmarkConfig:
        """Read a dedicated shared-protocol YAML, without reinterpreting legacy configs."""
        return cls.model_validate(yaml.safe_load(path.read_text()))
