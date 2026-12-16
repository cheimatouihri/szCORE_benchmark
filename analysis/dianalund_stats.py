"""Statistical comparison of the models on Dianalund, following the SzCORE challenge paper (Dan et al., ICML 2026).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

results = Path(sys.argv[1] if len(sys.argv) > 1 else "analysis/results")

# per-subject F1, one column per model
files = sorted(results.glob("*/*/dianalund_subjects.csv"))
long = pd.concat([pd.read_csv(f)[["subject", "f1"]].assign(model=f.parent.parent.name, run=f.parent.name)
                  for f in files])
wide = long.groupby(["subject", "model"]).f1.mean().unstack()
print("Runs per model:", long.groupby("model").run.nunique().to_dict())
print(f"Subjects: {len(wide)}, with an undefined F1 for some model: {wide.isna().any(axis=1).sum()} (dropped)\n")
wide = wide.dropna()

# mean F1, mean rank (1 = best on a subject, ties averaged), share of subjects with F1 = 0
ranks = wide.rank(axis=1, ascending=False)
summary = pd.DataFrame({"mean F1": wide.mean(), "mean rank": ranks.mean(),
                        "F1 = 0 (%)": 100 * (wide == 0).mean()}).sort_values("mean rank")
print(summary.round(3).to_string(), "\n")

chi2, p = stats.friedmanchisquare(*[wide[m] for m in wide])
print(f"Friedman: chi2 = {chi2:.2f}, p = {p:.2g}\n")


def cliffs_delta(a, b):
    """P(a > b) - P(a < b) over all pairs of values."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return (a > b).mean() - (a < b).mean()


def effect(d):
    """Usual thresholds for |delta| (Romano et al., 2006)."""
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


best = summary.index[0]
others = list(summary.index[1:])
res = pd.DataFrame({"p": [stats.wilcoxon(wide[best], wide[m]).pvalue for m in others],
                    "Cliff's delta": [cliffs_delta(wide[best], wide[m]) for m in others]}, index=others)
order = res.p.sort_values().index                          # Holm: i-th smallest p times (k - i), kept monotone
res.loc[order, "p (Holm)"] = np.maximum.accumulate([min(1, (len(order) - i) * res.p[m]) for i, m in enumerate(order)])
res["effect"] = res["Cliff's delta"].map(effect)
res["significant"] = res["p (Holm)"] < 0.05
print(f"Wilcoxon signed-rank vs {best}, Holm-corrected:")
print(res.round(4).to_string())