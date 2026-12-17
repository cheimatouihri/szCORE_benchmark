# Majority vote of a model's 5 fold models, from the TSVs szcore_predict.py already wrote for each fold: an 8 s window is
# a seizure when at least <k> folds (default 3) flagged it. Same windows and TSV format as szcore_predict.py, so it equals
# running the 5 models together, without rerunning them. Writes results/szcore/<model>_<time>_vote/<dataset>/.
# usage (from algorithms/shou2025_rocket/): python szcore/vote.py results/szcore/<model>_<time> <dataset> [k]
import sys, os, csv, glob, collections

run, ds, k = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
EPOCH = 8
for first in sorted(glob.glob(f'{run}_split_1/{ds}/**/*_events.tsv', recursive=True)):
    rel = os.path.relpath(first, f'{run}_split_1/{ds}')
    votes = collections.Counter()
    for f in range(1, 6):
        rows = list(csv.DictReader(open(f'{run}_split_{f}/{ds}/{rel}'), delimiter='\t'))
        for r in rows:
            if r['eventType'] == 'sz':
                votes.update(range(round(float(r['onset'])), round(float(r['onset']) + float(r['duration'])), EPOCH))
    events = []
    for t in sorted(w for w, n in votes.items() if n >= k):  # touching seizure windows become one event
        if events and events[-1][1] >= t:
            events[-1][1] = t + EPOCH
        else:
            events.append([t, t + EPOCH])
    date, duration = rows[0]['dateTime'], float(rows[0]['recordingDuration'])
    lines = [f'{a:.2f}\t{b - a:.2f}\tsz\tn/a\tn/a\t{date}\t{duration:.2f}' for a, b in events] or [f'0.00\t{duration:.2f}\tbckg\tn/a\tn/a\t{date}\t{duration:.2f}']
    out = f'{run}_vote/{ds}/{rel}'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'w').write('onset\tduration\teventType\tconfidence\tchannels\tdateTime\trecordingDuration\n' + '\n'.join(lines) + '\n')
print(f'{run}_vote/{ds}')
