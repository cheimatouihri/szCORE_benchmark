# Summary table of every variant: mean over the 14 Siena patients, per run and mean ± std over runs.
import glob, json, os, re, statistics as st
METRICS = ["Pre", "Rec", "Spe", "F1", "AUC", "Det"]
for source in ["released", "original", "ablation_volts", "reproduced"]:
    runs = {}
    for f in glob.glob(f"results/{source}/PN*/results.json"):
        m = re.match(r"(PN\d+)(?:_run(\d+))?$", os.path.basename(os.path.dirname(f)))
        runs.setdefault(int(m.group(2) or 0), {})[m.group(1)] = json.load(open(f))
    if not runs:
        continue
    print(f"\n=== {source} ===")
    for mode in ["raw", "+ECOD"]:
        per_run = {}
        for r, pts in sorted(runs.items()):
            per_run[r] = {k: st.mean(p[mode][k] for p in pts.values()) for k in METRICS}
            print(f"{mode:6} run {r} ({len(pts)} patients): " + "  ".join(f"{k} {per_run[r][k]:.3f}" for k in METRICS))
        if len(per_run) > 1:
            print(f"{mode:6} mean ± std over {len(per_run)} runs: " + "  ".join(
                f"{k} {st.mean(v[k] for v in per_run.values()):.3f}±{st.stdev(v[k] for v in per_run.values()):.3f}" for k in METRICS))
