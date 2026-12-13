"""One-time cache of the CHB-MIT training inputs, so fine-tuning stops re-reading ~287k pickles every epoch.

The authors' loader (upstream/datasets/chb_dataset.py) opens one pickle per window on the shared scratch, FFT-
resamples it to 2000 samples, reshapes it to (16, 10, 200) and divides by 100, every epoch. This script runs that
exact __getitem__ once per window (the authors' code, imported unchanged) and stores the result as float32 arrays:
    <CHB_OUT>/cache/{train,val,test}_x.npy   (N, 16, 10, 200) float32   (train ~37 GB, val ~3 GB, test ~2 GB)
    <CHB_OUT>/cache/{train,val,test}_y.npy   (N,) labels
    <CHB_OUT>/cache/{train,val,test}_files.txt   window file names, one per row
float32 is what the authors' collate turns every batch into (utils.util.to_tensor -> .float()), so the model
receives bit-identical inputs. reproduce/finetune.py reads the cache when CHB_CACHE is set.

usage: python reproduce/cache_chbmit.py        env: CHB_OUT (as run_chbmit.sh), NUM_WORKERS (default 8)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "upstream"))
from datasets import chb_dataset                                  # noqa: E402  (authors' loader, unchanged)

SEG = os.path.join(os.environ["CHB_OUT"], "processed_seg")
CACHE = os.path.join(os.environ["CHB_OUT"], "cache")
WORKERS = int(os.environ.get("NUM_WORKERS", "8"))
_ds = None


def _item(i):
    x, y = _ds[i]                                                 # authors' __getitem__: pickle -> resample -> /100
    return i, np.asarray(x, dtype=np.float32), y


def build(mode):
    global _ds
    if os.path.exists(os.path.join(CACHE, f"{mode}.done")):
        print(f"skip {mode} (cached)", flush=True)
        return
    _ds = chb_dataset.CustomDataset(SEG, mode)
    _ds.files = sorted(_ds.files)                                 # fixed row order; finetune.py maps by file name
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