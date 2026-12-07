"""Charts for the robustness slides, from robustness.py outputs.

    python robust_charts.py ROBUST_DIR OUT_DIR

monthly.png: IC and top 10% coverage by month for the best model at each horizon.
bootstrap.png: coverage with its 95% day-bootstrap interval for every main model, against break even.
time_of_day.png: IC, top 10% cost and coverage by half hour for the best model at each horizon
(only if oos_tod.py has written time_of_day.csv into ROBUST_DIR).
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
BEST = {"30s": "ridge_D", "1min": "logit_ridge@1.0.0", "5min": "h5m_gru@1.0.0"}
NAME = {"ridge_D": "ridge_D", "lightgbm": "LightGBM", "logit_ridge@1.0.0": "logit ridge",
        "torch_seq@1.0.0": "GRU", "h5m_gru@1.0.0": "GRU", "lgbm@1.0.0": "LightGBM"}
INK, INK2, GRID, BG = "#1d2433", "#5a6475", "#e4e6ea", "#fbfbf8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


mon = pd.read_csv(AN / "monthly.csv")
mon["label"] = pd.to_datetime(mon.month + "-01").dt.strftime("%b")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
for ax, col, title in ((axes[0], "ic", "rank IC"), (axes[1], "coverage", "coverage (top 10%, 1.0 = break even)")):
    ends = []
    for h in ORDER:
        d = mon[(mon.horizon == h) & (mon.model == BEST[h])].sort_values("month")
        ax.plot(d.label, d[col], color=COL[h], lw=2.5, marker="o", ms=8, markeredgecolor=BG, markeredgewidth=2)
        ends.append([d[col].iloc[-1], f"{h} {NAME[BEST[h]]}"])
    # spread the end labels so they never overlap
    lo, hi = mon[mon.model.isin(BEST.values())][col].agg(["min", "max"])
    gap = (hi - lo) * 0.05
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < gap:  # centre a colliding pair on its midpoint
            mid = (ends[i][0] + ends[i - 1][0]) / 2
            ends[i - 1][0], ends[i][0] = mid - gap / 2, mid + gap / 2
    for yv, lab in ends:
        ax.text(len(d) - 1 + 0.2, yv, lab, va="center", fontsize=13, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=16)
    ax.set_xlim(-0.3, len(d) + 1.6)
save(fig, "monthly.png")

b = pd.read_csv(AN / "bootstrap.csv")
b["h"] = pd.Categorical(b.horizon, ORDER)
b = b.sort_values(["h", "coverage"], ascending=[True, False]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(12, 5.2))
for i, r in b.iterrows():
    y = len(b) - 1 - i
    ax.plot([r.coverage_lo, r.coverage_hi], [y, y], color=COL[r.horizon], lw=4, solid_capstyle="round")
    ax.scatter([r.coverage], [y], s=120, color=COL[r.horizon], edgecolor=BG, linewidth=2, zorder=3)
    ax.text(r.coverage_hi + 0.02, y, f"{r.coverage:.3f}  ({r.coverage_lo:.3f} to {r.coverage_hi:.3f})",
            va="center", fontsize=13, color=INK2)
ax.set_yticks(range(len(b)), [f"{r.horizon}  {NAME[r.model]}" for _, r in b.iloc[::-1].iterrows()], color=INK)
ax.axvline(1, color=INK, lw=2, ls="--")
ax.text(0.99, len(b) - 0.5, "break even", ha="right", va="center", fontsize=13, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_xlim(min(-0.1, b.coverage_lo.min() - 0.03), 1.08)
ax.set_xlabel("coverage = top 10% gross edge / round-trip cost, with 95% interval from resampling days")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
save(fig, "bootstrap.png")

if (AN / "time_of_day.csv").exists():
    t = pd.read_csv(AN / "time_of_day.csv")
    slots = sorted(t.slot.unique())
    x = {s: i for i, s in enumerate(slots)}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    panels = (("ic", "rank IC"), ("top10_cost_bps", "round-trip cost of the top 10%, bps"),
              ("top10_coverage", "coverage (top 10% within the half hour)"))
    for ax, (col, title) in zip(axes, panels):
        for h in ORDER:
            d = t[(t.horizon == h) & (t.model == BEST[h])].sort_values("slot")
            ax.plot([x[s] for s in d.slot], d[col], color=COL[h], lw=2.5, marker="o", ms=7,
                    markeredgecolor=BG, markeredgewidth=2, label=f"{h} {NAME[BEST[h]]}")
        ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(0, len(slots), 2), [slots[i] for i in range(0, len(slots), 2)])
        ax.set_xlim(-0.5, len(slots) - 0.5)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=INK, fontsize=16)
    axes[0].text(0, axes[0].get_ylim()[1], "before\n10:00", ha="center", va="top", fontsize=12, color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=14,
               bbox_to_anchor=(0.5, 1.03))
    save(fig, "time_of_day.png")
print("wrote", OUT)
