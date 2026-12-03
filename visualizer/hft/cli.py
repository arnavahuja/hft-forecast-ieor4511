import argparse
import json
from pathlib import Path

import pandas as pd

from .bundle import load_bundle
from .data import load_quotes, synthetic
from .models import make_model
from .engine import Engine, Config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a reproducible historical execution replay")
    parser.add_argument("--bundle", help="Directory containing quotes.csv, forecasts.csv, config.json and manifest.json")
    parser.add_argument("--data")
    parser.add_argument("--model", help="Model spec; defaults to momentum outside bundle mode")
    parser.add_argument("--config", help="JSON configuration; overrides exported bundle settings when --bundle is used")
    parser.add_argument("--out", default="runs/demo")
    parser.add_argument("--size-multiplier", type=int, default=None)
    parser.add_argument("--min-date", help="Earliest New York session date; legacy non-bundle default is 2024-07-01")
    args = parser.parse_args(argv)
    overrides = json.loads(Path(args.config).read_text()) if args.config else None

    if args.bundle:
        if args.data or args.model or args.size_multiplier is not None:
            parser.error("--bundle already supplies data/model and sizes in shares; do not combine with --data, --model or --size-multiplier")
        bundle = load_bundle(args.bundle, config_overrides=overrides, min_date=args.min_date)
        quotes, model, config = bundle.quotes, bundle.model, bundle.config
        source = bundle.manifest.get("source", "V10 historical forecast replay")
        provenance = {"bundle": str(Path(args.bundle)), "bundle_manifest": bundle.manifest}
    else:
        multiplier = 1 if args.size_multiplier is None else args.size_multiplier
        quotes = load_quotes(args.data, size_multiplier=multiplier) if args.data else synthetic()
        cutoff = pd.Timestamp(args.min_date or "2024-07-01").date()
        quotes = quotes[quotes.timestamp.dt.tz_convert("America/New_York").dt.date >= cutoff]
        if quotes.empty:
            raise ValueError("No eligible quotes")
        config = Config(**overrides) if overrides is not None else Config()
        model = make_model(args.model or "momentum")
        source = args.data or "SYNTHETIC"
        provenance = {}

    engine = Engine(model, config)
    for _ in engine.replay(quotes):
        pass
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("orders", "fills", "predictions", "equity"):
        pd.DataFrame(getattr(engine, name)).to_csv(out / f"{name}.csv", index=False)
    result = {**engine.summary(), "data_source": source, "model": model.name,
              "config": config.__dict__, **provenance}
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
