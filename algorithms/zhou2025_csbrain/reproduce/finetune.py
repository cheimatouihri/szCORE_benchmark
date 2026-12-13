"""Runs the authors' upstream/finetune_main.py unchanged, with faster data loading.

1. Parallel data loading. The authors' data loaders (upstream/datasets/*_dataset.py) read one window at a time in
   the main process (DataLoader without num_workers), so the GPU waits. Every DataLoader gets `NUM_WORKERS`
   background processes.
2. CHB-MIT cache (optional, env CHB_CACHE = folder written by reproduce/cache_chbmit.py). The authors' CHB-MIT
   dataset re-reads and re-resamples ~287k pickles every epoch from the shared scratch. With the cache, its
   __getitem__ returns the stored result of that same computation instead.

Nothing that affects results changes: same windows, same order (the authors' file list; shuffling still happens in
the main process with the same seed), bit-identical inputs (the cache holds the float32 values the authors'
collate produces), same model, optimizer and metrics. Every command-line argument is passed through.

usage: python reproduce/finetune.py <finetune_main.py arguments>     env: NUM_WORKERS (default 8), CHB_CACHE
"""
import os
import runpy
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

N = int(os.environ.get("NUM_WORKERS", "8"))
CACHE = os.environ.get("CHB_CACHE")
_original_init = DataLoader.__init__


def _init_with_workers(self, *args, **kwargs):
    if N > 0 and kwargs.get("num_workers", 0) == 0:
        kwargs.update(num_workers=N, persistent_workers=True, pin_memory=torch.cuda.is_available())
    _original_init(self, *args, **kwargs)


DataLoader.__init__ = _init_with_workers
print(f"[reproduce] DataLoader num_workers={N}", flush=True)

upstream = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream")
sys.path.insert(0, upstream)

if CACHE:
    from datasets import chb_dataset                       # the module finetune_main.py imports: patched in place

    _chb_init = chb_dataset.CustomDataset.__init__

    def _cached_init(self, data_dir, mode="train"):
        _chb_init(self, data_dir, mode)                     # authors' file list, in the authors' order
        if not os.path.exists(os.path.join(CACHE, f"{mode}.done")):
            raise SystemExit(f"[reproduce] CHB_CACHE: {mode} not cached, run reproduce/cache_chbmit.py")
        names = open(os.path.join(CACHE, f"{mode}_files.txt")).read().split("\n")
        row = {n: i for i, n in enumerate(names)}
        self._rows = np.array([row[os.path.basename(f)] for f in self.files])   # KeyError if a window is missing
        self._x = np.load(os.path.join(CACHE, f"{mode}_x.npy"), mmap_mode="r")
        self._y = np.load(os.path.join(CACHE, f"{mode}_y.npy"))

    def _cached_getitem(self, idx):
        r = self._rows[idx]
        return np.asarray(self._x[r]), self._y[r]

    chb_dataset.CustomDataset.__init__ = _cached_init
    chb_dataset.CustomDataset.__getitem__ = _cached_getitem
    print(f"[reproduce] CHB-MIT inputs read from cache {CACHE}", flush=True)

sys.argv = [os.path.join(upstream, "finetune_main.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")