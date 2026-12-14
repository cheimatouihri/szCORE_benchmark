# Averages the SzCORE scores of a model's 5 fold models (results/szcore/<model>_<time>_split_<k>/<dataset>.json), the
# numbers in our report: each fold's mean over subjects, then the mean over the folds that have been scored.
# usage (from algorithms/shou2025_rocket/): python szcore/summary.py [results/szcore]
import sys, re, glob, json, collections

d = sys.argv[1] if len(sys.argv) > 1 else 'results/szcore'
runs = collections.defaultdict(list)
for f in sorted(glob.glob(f'{d}/*_split_*/*.json')):
    m = re.match(re.escape(d) + r'/(.+)_split_\d+/(.+)\.json', f)
    runs[m[1], m[2]].append(json.load(open(f)))
md = ['| Model | Dataset | Folds | Scoring | Sensitivity | Precision | F1 | False alarms per 24 h |', '|---|---|---|---|---|---|---|---|']
for (model, ds), js in sorted(runs.items()):
    for k, name in [('event_results', 'event'), ('sample_results', 'sample')]:
        mean = lambda m: sum(j[k][m] for j in js) / len(js)
        md.append(f"| {model} | {ds} | {len(js)} | {name} | {mean('sensitivity'):.3f} | {mean('precision'):.3f} | {mean('f1'):.3f} | {mean('fpRate'):.2f} |")
open(f'{d}/summary.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
