import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from helpers import PATIENTS, RESULTS

SOURCES = ["released", "original", "reproduced"]
METRICS = ["Pre", "Rec", "Spe", "F1", "AUC", "Det"]
MODE = "+ECOD" 

# Paper(Table B2): MR-EEGWaveNet-2, post-processed (+ECOD), mean of 3 runs
PAPER = pd.DataFrame({
    "Pre": [86.96, 30.89, 2.39, 2.15, 47.09, 2.05, 73.78, 13.02, 6.85, 9.76, 13.88, 4.70, 11.03, 97.22],
    "Rec": [91.03, 100.0, 90.91, 55.56, 76.25, 87.78, 88.41, 40.07, 83.33, 89.59, 94.32, 62.27, 68.18, 87.55],
    "Spe": [99.68, 98.11, 90.30, 89.35, 99.52, 92.24, 99.81, 97.50, 90.28, 89.04, 95.32, 97.24, 92.33, 99.98],
    "F1":  [0.888, 0.405, 0.047, 0.041, 0.581, 0.040, 0.801, 0.162, 0.122, 0.175, 0.241, 0.086, 0.187, 0.921],
    "AUC": [0.998, 0.999, 0.952, 0.966, 0.991, 0.963, 0.995, 0.778, 0.827, 0.945, 0.981, 0.918, 0.912, 0.965],
    "Det": [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 0.444, 1.000, 1.000, 1.000, 0.750, 1.000, 1.000],
}, index=PATIENTS)


def load(source):
    """Per-patient mean and std over runs, plus number of runs. None if no results."""
    rows = []
    for f in sorted((RESULTS / source).glob("PN*/results.json")):
        patient = f.parent.name.split("_")[0]          # PN00 or PN00_run1 -> PN00
        rows.append(dict(patient=patient, **json.loads(f.read_text())[MODE]))
    if not rows:
        return None
    df = pd.DataFrame(rows).groupby("patient")
    return df[METRICS].mean().reindex(PATIENTS), df[METRICS].std().reindex(PATIENTS), \
        df.size().reindex(PATIENTS).fillna(0).astype(int)


def main():
    found = {s: r for s in SOURCES if (r := load(s)) is not None}
    if not found:
        raise SystemExit(f"No results in {RESULTS}/<{'|'.join(SOURCES)}>/")

    blocks = {"paper": PAPER}
    for s, (mean, _, _) in found.items():
        blocks[s] = mean
    table = pd.concat(blocks, axis=1)
    table.loc["Mean"] = table.mean()
    pd.set_option("display.width", 200)
    print(f"{MODE}, mean over runs per patient")
    print(table.round(3).to_string())
    table.round(4).to_csv(RESULTS / "comparison.csv")

    print("\nF1 summary")
    print(f"  {'paper':9s} mean F1 {PAPER['F1'].mean():.3f}")
    for s, (mean, std, runs) in found.items():
        done = mean["F1"].notna()
        rho = spearmanr(PAPER.loc[done, "F1"], mean.loc[done, "F1"]).statistic if done.sum() > 2 else float("nan")
        print(f"  {s:9s} mean F1 {mean['F1'].mean():.3f} | patients {done.sum()}/14 | "
              f"runs per patient {runs[done].min()}-{runs[done].max()} | Spearman rho vs paper {rho:.2f}")
        missing = [p for p in PATIENTS if not done[p]]
        if missing:
            print(f"            missing: {' '.join(missing)}  (mean F1 is over available patients only)")

    x = np.arange(len(PATIENTS))
    bars = [("paper", PAPER["F1"], None)] + [(s, m["F1"], sd["F1"]) for s, (m, sd, _) in found.items()]
    w = 0.8 / len(bars)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, (name, f1, err) in enumerate(bars):
        ax.bar(x + (i - (len(bars) - 1) / 2) * w, f1.fillna(0), w, yerr=None if err is None else err.fillna(0),
               capsize=2, label=f"{name} (mean {f1.mean():.3f})")
    ax.set_xticks(x, PATIENTS)
    ax.set_ylabel(f"F1 ({MODE}, window-level)")
    ax.set_ylim(0, 1)
    ax.set_title("MR-EEGWaveNet-2 on Siena, LOSO: per-patient F1 (error bars = std over runs)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(bars))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(RESULTS / "comparison_f1.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved {RESULTS / 'comparison.csv'} and {RESULTS / 'comparison_f1.png'}")


if __name__ == "__main__":
    main()