"""Export English cost comparisons from completed daily result summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "original": "Original top/bottom",
    "cost_adjusted": "Cost-adjusted ranking",
    "covers_cost": "Forecast covers cost",
    "spread_50pct": "Lowest-spread 50%",
    "spread_25pct": "Lowest-spread 25%",
    **{f"threshold_{k:g}": f"Threshold k={k:g}" for k in (0.5, 1, 1.5, 2)},
    **{f"incremental_{k:g}": f"Incremental k={k:g}" for k in (0.5, 1, 1.5, 2)},
}


def save_figure(fig: Figure, folder: Path, stem: str) -> None:
    """Save the same figure in raster and vector formats."""
    fig.savefig(folder / f"{stem}.png", dpi=180)
    fig.savefig(folder / f"{stem}.pdf")
    plt.close(fig)


def comparison(data: pl.DataFrame, folder: Path) -> None:
    """Show spread expenditure and return together with participation and exposure."""
    full = data.filter(pl.col("segment") == "all")
    names = full["strategy"].to_list()
    y = np.arange(len(names))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 8),
        sharey=True,
        gridspec_kw={"width_ratios": [2.2, 1]},
        constrained_layout=True,
    )
    ax = axes[0]
    gross = full["gross_bps_day"].to_numpy()
    cost = full["spread_cost_bps_day"].to_numpy()
    net = full["net_bps_day"].to_numpy()
    ax.barh(y - 0.13, gross, height=0.25, label="Gross PnL", color="#267D69")
    ax.barh(y + 0.13, -cost, height=0.25, label="Spread cost (negative)", color="#D89463")
    ax.errorbar(
        net,
        y,
        xerr=np.vstack([net - full["net_ci_low"].to_numpy(), full["net_ci_high"].to_numpy() - net]),
        fmt="o",
        color="#173B62",
        ms=4,
        capsize=2,
        label="Net PnL and 95% day-block CI",
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [LABELS[n] for n in names], fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)
    ax.set_xlabel("Mean daily bps on fixed reference capital")
    ax.set_title("Gross PnL, observed net-trade spread cost, and net PnL")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    ax.barh(
        y,
        full["mean_gross_exposure"].to_numpy() * 100,
        height=0.5,
        color="#8FA9BC",
        label="Average gross exposure",
    )
    ax.plot(
        full["active_decision_share"].to_numpy() * 100,
        y,
        "o",
        color="#8C4261",
        label="Decisions opening a sleeve",
    )
    ax.set_xlim(-2, 105)
    ax.set_xlabel("Percent")
    ax.grid(axis="x", alpha=0.15)
    ax.set_title("Activity and capital exposure")
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(
        "Cost-aware trading on reproduced Ridge OOS forecasts\n"
        "47 stocks; 84 H1 sessions; 1-minute fill delay; 5-minute sleeves; no impact or commission",
        fontsize=12,
    )
    save_figure(fig, folder, "cost_aware_comparison")


def thresholds(data: pl.DataFrame, folder: Path) -> None:
    """Compare the fixed k grid across the pre-specified chronological segments."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    ks = [0.5, 1, 1.5, 2]
    segments = [
        ("early64", "Earlier 64 sessions", "#7A8E9A"),
        ("all", "All 84 sessions", "#174A70"),
        ("validation20", "Final 20 sessions", "#C56D35"),
    ]
    for ax, prefix, title in zip(
        axes,
        ("threshold", "incremental"),
        ("Full-spread threshold", "Incremental-cost threshold"),
        strict=True,
    ):
        for segment, label, color in segments:
            rows = [
                data.filter(
                    (pl.col("segment") == segment) & (pl.col("strategy") == f"{prefix}_{k:g}")
                ).to_dicts()[0]
                for k in ks
            ]
            ax.plot(ks, [r["net_bps_day"] for r in rows], "o-", label=label, color=color, ms=4)
            ax.fill_between(
                ks,
                [r["net_ci_low"] for r in rows],
                [r["net_ci_high"] for r in rows],
                alpha=0.10,
                color=color,
            )
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xticks(ks)
        ax.grid(alpha=0.15)
        ax.set(xlabel="Threshold multiple k", ylabel="Mean net daily bps", title=title)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Threshold sensitivity and the pre-specified chronological validation segment\n"
        "Shading: pointwise 95% five-session-block bootstrap intervals",
        fontsize=11,
    )
    save_figure(fig, folder, "threshold_validation")


def main() -> None:
    """Plot previously evaluated results without training or changing selections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    data = pl.read_csv(args.results / "strategy_summary.csv")
    comparison(data, args.results)
    thresholds(data, args.results)


if __name__ == "__main__":
    main()
