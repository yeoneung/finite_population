"""Plot the paired numerical means in normalized command units."""

from pathlib import Path
import csv, datetime as dt
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.patches import Patch

here = Path(__file__).resolve().parent
with (here / "simulation.csv").open(encoding="utf8", newline="") as f:
    raw = list(csv.DictReader(f))
rows = []
for demand in ["alternating", "delayed", "switching"]:
    a = [r for r in raw if r["group"] == "B" and r["steps"] == "1024" and r["demand"] == demand]
    assert [r["rule"] for r in a] == ["pointwise", "one_step", "recursive"]
    rows.append(
        dict(
            commands=[[float(r[f"command_{i}"]) for i in range(8)] for r in a],
            delivery=dict(means=[float(r["delivery"]) for r in a]),
        )
    )
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.titlesize": 8.7,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(7, 2.04), sharey=True)
fig.subplots_adjust(top=0.701, bottom=0.24, left=0.085, right=0.994, wspace=0.095)
colors = ["#8091a1", "#df8a23", "#006b73"]
labels = ["Pointwise", "One step", "Full recursion"]
for j, (ax, row, title) in enumerate(
    zip(axes, rows, ["(a) Alternating", "(b) Delayed", "(c) State-dependent"])
):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#dce2e7", lw=0.55)
    ax.tick_params(axis="both", length=0, pad=2.7)
    ax.set_ylim(0, 1.57)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:.1f}"))
    if not j:
        ax.set_ylabel("Mean command", labelpad=3)
    ax.set_title(title, loc="left", color="#182f49", pad=5)
    ax.set_xlim(-0.48, 7.48)
    ax.set_xticks(range(8))
    ax.spines["bottom"].set_color("#647785")
    for k, (name, color) in enumerate(zip(labels, colors)):
        y = row["commands"][k]
        assert abs(np.mean(y) - row["delivery"]["means"][k]) < 1e-12
        ax.bar(
            np.arange(8) + 0.254 * (k - 1),
            y,
            width=0.222,
            color=color,
            edgecolor="none",
            zorder=3,
        )
    ax.set_xlabel("Update index", labelpad=2.8)
fig.legend(
    handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, labels)],
    loc="upper center",
    ncol=3,
    bbox_to_anchor=(0.51, 1.03),
    frameon=False,
    handlelength=1.4,
    handletextpad=0.5,
    columnspacing=2.3,
)
fig.savefig(
    here / "delivery.pdf",
    metadata={
        "Title": "Mean issued commands in group B",
        "Author": "Hyuk Jun Kweon and Yeoneung Kim",
        "CreationDate": dt.datetime(2026, 12, 23, tzinfo=dt.timezone.utc),
    },
)
plt.close(fig)
