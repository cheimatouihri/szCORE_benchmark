# Collect runs/*/results.json into the paper's Tables I-IV (markdown, in %)
# usage: python report.py [runs_dir]
import sys, json, glob, numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else 'runs'
R = [json.load(open(f)) for f in sorted(glob.glob(f'{out}/*/results.json'))]
ARCH = dict(lstm='CNN-LSTM', gru='CNN-GRU', ft='CNN-FT', merged='CNN-Merged')
INP = dict(avg='Average', bip='Bipolar', spec='Spectral', multi='Multi-Input')
lab = lambda r: f"| {ARCH[r['args']['model']]} | {INP[r['name'].split('_')[1]]} |"
pct = lambda v: '-' if v is None else f'{100 * v:.2f}'
row = lambda m: ' | '.join(pct(m[k]) for k in ['bacc', 'sens', 'spec', 'auc']) + ' |'
first = [r for r in R if r['args']['seed'] == 0] or R

md = ['## Table I: validation (dev), ranked by ROC AUC', '| Architecture | Input | Epoch | BACC | Sens. | Spec. | ROC AUC |', '|---|---|---|---|---|---|---|']
md += [f"{lab(r)} {r['epoch']} | {row(r['dev'])}" for r in sorted(first, key=lambda r: -r['dev']['auc'])]
md += ['', '## Table II: test (eval), dev-optimal threshold, ranked by ROC AUC', '| Architecture | Input | BACC | Sens. | Spec. | ROC AUC |', '|---|---|---|---|---|---|']
md += [f"{lab(r)} {row(r['eval'])}" for r in sorted(first, key=lambda r: -r['eval']['auc'])]

md += ['', '## Table III: mean ± std over seeds', '| Model | Seeds | Dev BACC | Dev ROC AUC | Eval BACC | Eval ROC AUC |', '|---|---|---|---|---|---|']
for cfg in sorted({r['name'].rsplit('_s', 1)[0] for r in R}):
    rs = [r for r in R if r['name'].rsplit('_s', 1)[0] == cfg]
    if len(rs) > 1:
        ms = [np.array([r[s][k] for r in rs]) * 100 for s in ['dev', 'eval'] for k in ['bacc', 'auc']]
        md.append(f'| {cfg} | {len(rs)} | ' + ' | '.join(f'{m.mean():.2f} ± {m.std(ddof=1):.2f}' for m in ms) + ' |')

md += ['', '## Table IV: eval sensitivity at ~75 % specificity, ranked by overall', '| Architecture | Input | Overall | Focal | Generalized |', '|---|---|---|---|---|']
md += [f"{lab(r)} " + ' | '.join(pct(r['types'][k]) for k in ['overall', 'focal', 'generalized']) + ' |'
       for r in sorted(first, key=lambda r: -r['types']['overall'])]

open(f'{out}/report.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
