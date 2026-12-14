# Saves a copy of a Detach-ROCKET or ensemble model without its training features (_feature_matrix, kept by fit but
# never used by predict), so the shared models are small enough to download. Stops if the copy predicts differently
# on 64 random windows. usage (from algorithms/shou2025_rocket/): python szcore/slim_model.py <model.pkl> <out_dir>
import sys, os, shutil, joblib, numpy as np
from szcore_predict import load_model

src, out = sys.argv[1:3]
m = load_model(src)
X = np.random.default_rng(0).standard_normal((64, 19, 1024)).astype(np.float32)  # 64 windows: 19 channels, 8 s at 128 Hz
before = m.predict(X)
for d in getattr(m, 'derockets', [m]):
    d._feature_matrix = None
os.makedirs(out, exist_ok=True)
dst = os.path.join(out, os.path.basename(src))
joblib.dump(m, dst)
shutil.copy(src.replace('.pkl', '_config.yaml'), out)
assert (load_model(dst).predict(X) == before).all(), 'slim copy predicts differently'
print(dst, round(os.path.getsize(dst) / 1e6, 1), 'MB, same predictions', flush=True)
