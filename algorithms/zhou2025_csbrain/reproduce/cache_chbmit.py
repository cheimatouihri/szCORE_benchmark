"""One-time cache of the CHB-MIT training inputs, so fine-tuning stops re-reading ~287k pickles every epoch.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "upstream"))
from datasets import chb_dataset  # noqa: E402  (authors' loader, unchanged)

SEG = os.path.join(os.environ["CHB_OUT"], "processed_seg")
CACHE = os.path.join(os.environ["CHB_OUT"], "cache")
WORKERS = int(os.environ.get("NUM_WORKERS", "8"))
_ds = None


def _item(i):
    x, y = _ds[i]  # authors' __getitem__: pickle -> resample -> /100
    return i, np.asarray(x, dtype=np.float32), y


def build(mode):
    global _ds
    if os.path.exists(os.path.join(CACHE, f"{mode}.done")):
        print(f"skip {mode} (cached)", flush=True)
        return
    _ds = chb_dataset.CustomDataset(SEG, mode)
    _ds.files = sorted(_ds.files)                         
    n = len(_ds)
    X = np.lib.format.open_memmap(os.path.join(CACHE, f"{mode}_x.npy"), mode="w+", dtype=np.float32,
                                  shape=(n, 16, 10, 200))
    Y = np.zeros(n, dtype=np.int64)
    with Pool(WORKERS) as pool:                                   # fork: workers inherit _ds
        for k, (i, x, y) in enumerate(pool.imap_unordered(_item, range(n), chunksize=256)):
            X[i], Y[i] = x, y
            if k % 20000 == 0:
                print(f"{mode}: {k}/{n}", flush=True)
    X.flush()
    np.save(os.path.join(CACHE, f"{mode}_y.npy"), Y)
    with open(os.path.join(CACHE, f"{mode}_files.txt"), "w") as f:
        f.write("\n".join(os.path.basename(p) for p in _ds.files))
    open(os.path.join(CACHE, f"{mode}.done"), "w").close()
    print(f"{mode}: {n} windows, {int(Y.sum())} seizure", flush=True)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    for mode in ["val", "test", "train"]:
        build(mode)