# Entry point of the SzCORE image: detects seizures in one EDF with the 5 fold models in /app/models and writes SzCORE's
# events TSV, the same way szcore_predict.py does. An 8 s window is a seizure when at least 3 of the 5 models flag it,
# as szcore/vote.py does from the folds' TSVs. usage: python -m algo <in.edf> <out.tsv>
import sys, glob
import numpy as np
from algo.szcore_predict import load_model, predict_windows, write_tsv


class Vote:
    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return sum(np.asarray(m.predict(X)).astype(int) for m in self.models) >= 3


edf, tsv = sys.argv[1:3]
write_tsv(tsv, *predict_windows(edf, Vote([load_model(f) for f in sorted(glob.glob('/app/models/*.pkl'))])))
