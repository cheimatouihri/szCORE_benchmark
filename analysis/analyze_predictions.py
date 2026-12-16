"""Per-subject scores of one model on one SzCORE dataset, for analysis/dianalund_stats.py.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from epilepsy2bids.annotations import Annotations
from szcore_evaluation.evaluate import Result
from timescoring import scoring
from timescoring.annotations import Annotation

MODEL, HYP, DATASET = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
REF = Path(sys.argv[4] if len(sys.argv) > 4 else "data/bids") / DATASET
OUT = Path("analysis/results") / MODEL
FS = 1                                                     # as szcore_evaluation

subjects = []
for subject in sorted(REF.glob("sub-*")):
    ev, sa, n_rec = Result(), Result(), 0
    for ref_tsv in sorted(subject.glob("**/*_events.tsv")):
        n_rec += 1
        ref = Annotations.loadTsv(ref_tsv)
        ref = Annotation(ref.getMask(FS), FS)
        hyp_tsv = HYP / ref_tsv.relative_to(REF)
        hyp = Annotation(np.zeros_like(ref.mask), FS)
        if hyp_tsv.exists():
            try:
                m = Annotations.loadTsv(hyp_tsv).getMask(FS)
                hyp = Annotation(m, FS) if len(m) == len(ref.mask) else hyp   # duration_tolerance 0, as the scorer
            except IndexError:
                pass
        try:
            es, ss = scoring.EventScoring(ref, hyp), scoring.SampleScoring(ref, hyp)
        except ValueError:                                 # the scorer's fallback: score as "no detection"
            hyp = Annotation(np.zeros_like(ref.mask), FS)
            es, ss = scoring.EventScoring(ref, hyp), scoring.SampleScoring(ref, hyp)
        ev += Result(es)
        sa += Result(ss)
    ev.computeScores()
    sa.computeScores()
    subjects.append(dict(subject=subject.name, recordings=n_rec, hours=ev.duration / 3600, seizures=ev.refTrue,
                         tp=ev.tp, fp=ev.fp, sensitivity=ev.sensitivity, precision=ev.precision, f1=ev.f1,
                         fp_per_24h=ev.fpRate, sample_sensitivity=sa.sensitivity, sample_precision=sa.precision,
                         sample_f1=sa.f1))

OUT.mkdir(parents=True, exist_ok=True)
path = OUT / f"{DATASET}_subjects.csv"
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(subjects[0]) if subjects else ["subject"])
    w.writeheader()
    w.writerows(subjects)
print("wrote", path)

means = {k: np.nanmean([s[k] for s in subjects]) for k in ("sensitivity", "precision", "f1", "fp_per_24h")}
print(f"{MODEL} / {DATASET}: {len(subjects)} subjects, mean over subjects: "
      + ", ".join(f"{k} {v:.4f}" for k, v in means.items()))
official = HYP.resolve().with_suffix(".json")          # next to the real folder if HYP is a link
if official.exists():
    o = json.load(open(official))["event_results"]
    diff = max(abs(means[a] - o[b]) for a, b in [("sensitivity", "sensitivity"), ("precision", "precision"),
                                                 ("f1", "f1"), ("fp_per_24h", "fpRate")])
    print(f"check against {official}: largest difference {diff:.2e}", "(OK)" if diff < 1e-9 else "(MISMATCH)")