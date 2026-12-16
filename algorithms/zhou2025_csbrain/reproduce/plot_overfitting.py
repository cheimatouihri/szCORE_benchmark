"""Training loss and validation balanced accuracy per epoch for the 5 CHB-MIT fine-tuning seeds.
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

LOGS = sys.argv[1] if len(sys.argv) > 1 else "results/logs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/figures"
LINE = re.compile(r"Epoch (\d+) : Training Loss: ([\d.]+), acc: ([\d.]+)")
ACCENT, SEED, INK, MUTED, GRID = "#257de0", "#b8b8b8", "#191919", "#666666", "#e6e6e6"

runs = {}
for f in sorted(glob.glob(os.path.join(LOGS, "chbmit_seed*.log"))):
    seed = int(re.search(r"seed(\d+)", f).group(1))
    rows = [(int(e), float(l), float(a)) for e, l, a in LINE.findall(open(f, errors="ignore").read())]
    if rows:
        runs[seed] = np.array(sorted(dict((r[0], r) for r in rows).values()))   # one row per epoch
if not runs:
    raise SystemExit(f"no 'Epoch N : Training Loss' lines in {LOGS}/chbmit_seed*.log")
for s, r in runs.items():
    print(f"seed {s}: {len(r)} epochs, best val BAcc {r[:, 2].max():.4f} at epoch {int(r[r[:, 2].argmax(), 0])}")

n = min(len(r) for r in runs.values())                      
ep = np.arange(1, n + 1)
FLOOR = 1e-5                                                
loss = np.maximum(np.stack([r[:n, 1] for r in runs.values()]), FLOOR) 
acc = np.stack([r[:n, 2] for r in runs.values()])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)

best0 = [(int(r[r[:, 2].argmax(), 0]), r[:, 2].max()) for r in runs.values()]
for ax, y, title, ylabel in [(a1, loss, "Training loss", "BCE loss (log scale)"),
                             (a2, acc, "Validation balanced accuracy", "balanced accuracy")]:
    for row in y:
        ax.plot(ep, row, color=SEED, lw=1, zorder=1)
    ax.plot(ep, y.mean(0), color=ACCENT, lw=2, zorder=2)
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.5, n)
    ax.margins(y=0.08)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axvspan(0.5, max(b[0] for b in best0) + 0.5, color=ACCENT, alpha=0.08, lw=0, zorder=0)
a1.set_yscale("log")
a1.axhline(FLOOR, color=MUTED, lw=0.8, ls=":", zorder=0)
a1.text(n, FLOOR, "logged as 0.00000 ", color=MUTED, fontsize=7, ha="right", va="bottom")

best = [(int(r[r[:, 2].argmax(), 0]), r[:, 2].max()) for r in runs.values()]
a2.scatter([b[0] for b in best], [b[1] for b in best], s=28, color=ACCENT, edgecolor="white",
           linewidth=1.5, zorder=3)
last = max(best)                                             # latest kept epoch
a2.annotate(f"kept checkpoints\n(epochs {min(b[0] for b in best)}-{last[0]} of {n})", xy=last,
            xytext=(0.35, 0.72), textcoords="axes fraction", color=INK, fontsize=8,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))

handles = [plt.Line2D([], [], color=SEED, lw=1), plt.Line2D([], [], color=ACCENT, lw=2),
           plt.Line2D([], [], marker="o", ls="", color=ACCENT, markeredgecolor="white", markersize=6)]
fig.legend(handles, [f"one seed ({len(runs)} seeds)", "mean over seeds", "best validation epoch (kept)"],
           loc="outside lower center", ncol=3, frameon=False, fontsize=8)

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, f"csbrain_chbmit_overfitting.png"), dpi=200)
print("saved", os.path.join(OUT, "csbrain_chbmit_overfitting.png"))