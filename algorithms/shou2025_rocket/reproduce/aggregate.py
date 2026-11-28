# Builds the paper's tables from the per-recording CSVs that evaluate.py and
# evaluate_FFT.py write. As described in Sec. 3.1: metrics are averaged over the evaluation recordings of a fold
# (NaN, e.g. sensitivity of a recording without seizures, is skipped), then median (min - max) over the 5 folds.
# 
# usage: python reproduce/aggregate.py [results_dir]

import sys, os, re, glob
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else './results'
NAMES = {'detach_rocket': 'D-ROCKET', 'detach_ensemble': 'D-ROCKET Ens.', 'fft': 'STFT + SVM', 'catch22': 'catch22 + RF', 'EEGNet': 'EEGNet'}
rows = []
for f in glob.glob(f'{d}/*_results.csv'):
    m = re.match(r'(.+)_(\d{4}_\d{6})_split_(\d+).*\.pkl_(TUSZ|Siena|CHBMIT)_results\.csv', os.path.basename(f))
    if m:  # one row per (model, training run, fold, dataset): the mean over that fold's recordings
        rows.append(dict(model=m[1], run=m[2], fold=int(m[3]), dataset=m[4], **pd.read_csv(f).drop(columns='subject_id').mean()))
if not rows:
    sys.exit(f'no results in {d} yet')
df = pd.DataFrame(rows)

md = []
for ds in [x for x in ['TUSZ', 'Siena', 'CHBMIT'] if x in set(df['dataset'])]:
    md += [f'## {ds}', '| Model | Run | Level | Folds | Sens. | Prec. | F1 | FPR/24h |', '|---|---|---|---|---|---|---|---|']
    for (model, run), g in df[df['dataset'] == ds].groupby(['model', 'run']):
        for level, p in [('Epoch', 'sample'), ('Event', 'event')]:
            cells = [f'{g[c].median():.{n}f} ({g[c].min():.{n}f} - {g[c].max():.{n}f})'
                     for c, n in [(f'{p}_sensitivity', 2), (f'{p}_precision', 2), (f'{p}_f1', 2), (f'{p}_fpRate', 0)]]
            md.append(f'| {NAMES.get(model, model)} | {run} | {level} | {len(g)} | ' + ' | '.join(cells) + ' |')
    md.append('')
open(f'{d}/summary.md', 'w').write('\n'.join(md))
print('\n'.join(md))
