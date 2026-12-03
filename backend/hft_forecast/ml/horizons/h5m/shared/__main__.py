"""Build and evaluate h5m with the shared40/full-2024/forward-window protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from hft_forecast.core.run_config import PluginRef
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.horizons.h5m.shared.config import BenchmarkConfig, CostSpec
from hft_forecast.ml.horizons.h5m.shared.dataset import build_dataset, check_data
from hft_forecast.ml.horizons.h5m.shared.run import score, train


def main() -> None:
    """Keep the new benchmark entry point distinct from historical single-price trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check-data", "build", "train", "score"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--minute-quotes", type=Path)
    parser.add_argument("--label-quotes", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--model-config",
        type=Path,
        help="Reuse only features and model from an existing h5m config; dates/labels stay shared",
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fees-bps", type=float, help="All commissions/exchange fees for a round trip"
    )
    parser.add_argument("--taxes-bps", type=float, help="Applicable total taxes for a round trip")
    parser.add_argument("--cost-source", help="Fee schedule/source or explicit zero-cost scenario")
    args = parser.parse_args()
    config = BenchmarkConfig.load(args.config)
    if args.model_config is not None:
        previous = ExperimentConfig.load(args.model_config)
        refs = {
            ref.name: ref
            for ref in [
                previous.model,
                PluginRef(name="last_sign", params={"column": "f_logret_5"}),
                PluginRef(name="zero"),
            ]
        }
        config = BenchmarkConfig.model_validate(
            {
                **config.model_dump(),
                "features": previous.features,
                "models": list(refs.values()),
            }
        )
    update = config.costs.model_dump()
    for field in ("fees_bps", "taxes_bps", "cost_source"):
        value = getattr(args, field)
        if value is not None:
            update["source" if field == "cost_source" else field] = value
    config = BenchmarkConfig.model_validate(
        {
            **config.model_dump(),
            "costs": CostSpec.model_validate(update),
        }
    )
    if args.action in {"check-data", "build"}:
        if args.minute_quotes is None or args.label_quotes is None:
            parser.error("--minute-quotes and --label-quotes are required")
        if args.action == "check-data":
            check_data(args.minute_quotes, args.label_quotes, config, args.out)
        else:
            build_dataset(args.minute_quotes, args.label_quotes, config, args.out)
    elif args.action == "train":
        if args.dataset is None:
            parser.error("--dataset is required")
        train(args.dataset, config, args.out)
    else:
        if args.predictions is None:
            parser.error("--predictions is required")
        score(args.predictions, config, args.out)


if __name__ == "__main__":
    main()
