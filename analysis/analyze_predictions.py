"""Per-subject and per-seizure scores of one model on one SzCORE dataset, for analysis/model_analysis.ipynb.
"""
import csv
import json
import os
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

P = scoring.EventScoring.Parameters()                      # SzCORE defaults: 30 s before, 60 s after, any overlap


def detected_events(es):
    """(start, end, detected) for each reference event, repeating the true-positive loop of
    timescoring.scoring.EventScoring (same extension, same overlap rule), so the detections add up to es.tp."""
    extended = scoring.EventScoring._extendEvents(es.ref, P.toleranceStart, P.toleranceEnd).events
    if len(extended) != len(es.ref.events):
        raise RuntimeError("extended and reference events differ in number")
    out = []
    for (start, end), (a, b) in zip(es.ref.events, extended):
        overlap = (np.sum(es.hyp.mask[round(a * es.fs):round(b * es.fs)]) / es.fs) / (b - a)
        out.append((start, end, bool(overlap > P.minOverlap + 1e-6)))
    assert sum(hit for _, _, hit in out) == es.tp
    return out


subjects, seizures = [], []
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
                hyp = Annotation(m, FS) if len(m) == len(ref.mask) else hyp  
            except IndexError:
                pass
        try:
            es, ss = scoring.EventScoring(ref, hyp), scoring.SampleScoring(ref, hyp)
        except ValueError:                       
            hyp = Annotation(np.zeros_like(ref.mask), FS)
            es, ss = scoring.EventScoring(ref, hyp), scoring.SampleScoring(ref, hyp)
        ev += Result(es)
        sa += Result(ss)

        for start, end, hit in detected_events(es):
            seizures.append(dict(subject=subject.name, recording=str(ref_tsv.relative_to(REF)), onset_s=start,
                                 duration_s=end - start, detected=hit))
    ev.computeScores()
    sa.computeScores()
    subjects.append(dict(subject=subject.name, recordings=n_rec, hours=ev.duration / 3600, seizures=ev.refTrue,
                         tp=ev.tp, fp=ev.fp, sensitivity=ev.sensitivity, precision=ev.precision, f1=ev.f1,
                         fp_per_24h=ev.fpRate, sample_sensitivity=sa.sensitivity, sample_precision=sa.precision,
                         sample_f1=sa.f1))

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in [("subjects", subjects), ("seizures", seizures)]:
    path = OUT / f"{DATASET}_{name}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["subject"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)

means = {k: np.nanmean([s[k] for s in subjects]) for k in ("sensitivity", "precision", "f1", "fp_per_24h")}
print(f"{MODEL} / {DATASET}: {len(subjects)} subjects, mean over subjects: "
      + ", ".join(f"{k} {v:.4f}" for k, v in means.items()))
official = HYP.with_suffix(".json")
if official.exists():
    o = json.load(open(official))["event_results"]
    diff = max(abs(means[a] - o[b]) for a, b in [("sensitivity", "sensitivity"), ("precision", "precision"),
                                                 ("f1", "f1"), ("fp_per_24h", "fpRate")])
    print(f"check against {official}: largest difference {diff:.2e}", "(OK)" if diff < 1e-9 else "(MISMATCH)")