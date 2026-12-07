"""Charts for the cross-horizon results deck, from per_name_breakeven.py outputs.

    python make_charts.py AN_DIR OUT_DIR

AN_DIR holds pooled.csv, tail_curve.csv and per_name.csv for all three horizons. Each horizon is shown
with its best model by top-decile gross edge (the baselines are left out of that choice).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
COL = {"30s": "#257de0", "1min": "#f47230", "5min": "#00b894"}
ORDER = ["30s", "1min", "5min"]
INK, INK2, GRID, BG = "#1d2433", "#5a6475", "#e4e6ea", "#fbfbf8"
BASE = ("last_sign", "zero")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG})

pooled = pd.read_csv(AN / "pooled.csv")
tails = pd.read_csv(AN / "tail_curve.csv")
names = pd.read_csv(AN / "per_name.csv")
for d in (pooled, tails, names):
    d["base"] = (d.model.str.split("@").str[0].str.replace("torch_seq", "gru", regex=False)
                 .str.replace("h5m_", "", regex=False))
models = pooled[~pooled.base.isin(BASE)]
best = models.loc[models.groupby("horizon").gross_bps.idxmax()].set_index("horizon").loc[ORDER]
print(best[["model", "ic", "ic_t", "gross_bps", "spread_bps", "cost_bps", "coverage"]])


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. edge against cost, best model per horizon
fig, ax = plt.subplots(figsize=(11, 5.6))
x = range(len(ORDER))
for i, h in enumerate(ORDER):
    r = best.loc[h]
    ax.bar(i - 0.2, r.gross_bps, 0.38, color=COL[h], edgecolor=BG, linewidth=2)
    ax.bar(i + 0.2, r.spread_bps, 0.38, color="#c9ced6", edgecolor=BG, linewidth=2)
    ax.bar(i + 0.2, r.cost_bps - r.spread_bps, 0.38, bottom=r.spread_bps, color="#8b93a1",
           edgecolor=BG, linewidth=2)
    ax.text(i - 0.2, r.gross_bps + 0.15, f"{r.gross_bps:.2f}", ha="center", va="bottom", color=INK, fontsize=16,
            fontweight="bold")
    ax.text(i + 0.2, r.cost_bps + 0.15, f"{r.cost_bps:.1f}", ha="center", va="bottom", color=INK, fontsize=16)
ax.set_xticks(list(x), [f"{h}\n{best.loc[h].base}" for h in ORDER], color=INK, fontsize=16)
ax.set_ylabel("basis points per round trip")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#c9ced6", label="full quoted spread"),
                   Patch(color="#8b93a1", label="fees (1.288 bps)")], frameon=False, loc="upper left", fontsize=14, ncol=2)
ax.set_ylim(0, max(best.cost_bps) * 1.3)
save(fig, "edge_vs_cost.png")

# 2. IC by model, every horizon (each horizon's own test window)
fig, ax = plt.subplots(figsize=(11, 6))
rows = pooled[pooled.base != "zero"].copy()
rows["h"] = pd.Categorical(rows.horizon, ORDER)
rows = rows.sort_values(["h", "ic"], ascending=[True, False]).reset_index(drop=True)
y = 0
ticks, labels = [], []
for h in ORDER:
    for _, r in rows[rows.horizon == h].iterrows():
        base = r.base in BASE
        ax.plot([0, r.ic], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter([r.ic], [y], s=110, color=INK2 if base else COL[h], zorder=3, edgecolor=BG, linewidth=2)
        ax.text(max(r.ic, 0) + 0.0015, y, f"t = {r.ic_t:.0f}", va="center", fontsize=12, color=INK2)
        ticks.append(y)
        labels.append(f"{h}  {r.base}")
        y -= 1
    y -= 0.7
ax.set_yticks(ticks, labels, fontsize=13)
ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("rank IC on non-overlapping rows (pooled Spearman)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "ic_by_model.png")

# 3. tail curve: edge and spread as the forecast threshold tightens, best model per horizon
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
for ax, h in zip(axes, ORDER):
    t = tails[(tails.horizon == h) & (tails.model == best.loc[h].model)].sort_values("top_share", ascending=False)
    xs = range(len(t))
    ax.plot(list(xs), t.spread_bps + 1.288, color="#8b93a1", lw=2, marker="o", ms=8, label="round-trip cost")
    ax.plot(list(xs), t.gross_bps, color=COL[h], lw=2.5, marker="o", ms=8, label="gross edge")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(list(xs), [f"{s:g}%" for s in t.top_share * 100], fontsize=12)
    ax.set_title(f"{h}  ({best.loc[h].base})", color=INK, fontsize=16, loc="left")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    last = t.iloc[-1]
    ax.text(len(t) - 1, last.gross_bps, f" {last.gross_bps:.1f}", color=INK, va="bottom", fontsize=13)
    ax.text(len(t) - 1, last.spread_bps + 1.288, f" {last.spread_bps + 1.288:.1f}", color=INK2, va="bottom", fontsize=13)
axes[0].set_ylabel("basis points")
axes[1].set_xlabel("share of forecasts traded (largest |forecast| first)")
axes[0].legend(frameon=False, loc="upper left", fontsize=13)
save(fig, "tail_curve.png")

# 4. per-name coverage, best model per horizon
fig, ax = plt.subplots(figsize=(13, 5.6))
meds = {}
for i, h in enumerate(ORDER):
    n = names[(names.horizon == h) & (names.model == best.loc[h].model)].sort_values("coverage")
    jitter = [(k / max(len(n) - 1, 1) - 0.5) * 0.5 for k in range(len(n))]
    thin = n.n_top < 100
    xs = [i + j for j in jitter]
    ax.scatter([x for x, t in zip(xs, thin) if not t], n.coverage[~thin], s=70, color=COL[h], edgecolor=BG,
               linewidth=1.5, zorder=3)
    ax.scatter([x for x, t in zip(xs, thin) if t], n.coverage[thin], s=70, facecolor=BG, edgecolor=COL[h],
               linewidth=2, zorder=3)
    top = n.iloc[-1]
    ax.text(i + jitter[-1] + 0.04, top.coverage, f"{top['name']} {top.coverage:.2f}\n{int(top.n_top)} trades, t = {top.gross_t:.1f}",
            fontsize=12, color=INK, va="center")
    sig = int(((n.gross_t > 2) & (n.coverage >= 1)).sum())
    print(h, "names with coverage >= 1 and t > 2:", sig, "| thin names:", int(thin.sum()))
    med = n.coverage.median()
    ax.plot([i - 0.32, i + 0.32], [med, med], color=INK, lw=2, zorder=4)
    meds[h] = med
ax.axhline(0, color=INK2, lw=1)
ax.set_xticks(range(3), [f"{h}  {best.loc[h].base}\nmedian {meds[h]:.2f}" for h in ORDER],
              color=INK, fontsize=15)
ax.set_ylabel("coverage = gross edge / round-trip cost")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.set_xlim(-0.5, 2.9)
ax.text(2.88, -0.55, "black bar = median name; hollow = under 100 trades", ha="right", fontsize=12, color=INK2)
save(fig, "per_name_coverage.png")
best.to_csv(OUT / "best_by_horizon.csv")
