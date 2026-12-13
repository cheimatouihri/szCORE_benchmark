# Copy of chb_dataset.py for reproducible runs (used by both the _deterministic and the _statrepro versions).
# Changes vs. chb_dataset.py:
#   1. The file list is sorted. os.listdir() returns files in filesystem order, which is not guaranteed to be the same
#      across machines/filesystems, and the shuffled training order is a permutation of that list.
#   2. The training DataLoader shuffles with its own torch.Generator seeded from params.seed, so the batch order no
#      longer depends on how much of the global RNG was consumed before (e.g. by model initialisation).
#   3. num_workers stays at 0 (as upstream, which never passes params.num_workers), so data loading runs in the main
#      process and needs no per-worker seeding.
import os
import pickle

import numpy as np
import torch
from scipy import signal
from torch.utils.data import Dataset, DataLoader

from utils.util import to_tensor


class CustomDataset(Dataset):
    def __init__(
            self,
            data_dir,
            mode='train',
    ):
        super(CustomDataset, self).__init__()
        self.files = [os.path.join(data_dir, mode, file) for file in sorted(os.listdir(os.path.join(data_dir, mode)))]

    def __len__(self):
        return len((self.files))

    def __getitem__(self, idx):
        file = self.files[idx]
        with open(file, 'rb') as fh:
            data_dict = pickle.load(fh)
        data = data_dict['X']
        label = data_dict['y']
        data = signal.resample(data, 2000, axis=1)
        data = data.reshape(16, 10, 200)
        return data/100, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label)


class LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
        train_set = CustomDataset(self.datasets_dir, mode='train')
        val_set = CustomDataset(self.datasets_dir, mode='val')
        test_set = CustomDataset(self.datasets_dir, mode='test')
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))
        train_generator = torch.Generator()
        train_generator.manual_seed(self.params.seed)
        data_loader = {
            'train': DataLoader(
                train_set,
                batch_size=self.params.batch_size,
                collate_fn=train_set.collate,
                shuffle=True,
                generator=train_generator,
                num_workers=0,
            ),
            'val': DataLoader(
                val_set,
                batch_size=self.params.batch_size,
                collate_fn=val_set.collate,
                shuffle=False,
                num_workers=0,
            ),
            'test': DataLoader(
                test_set,
                batch_size=self.params.batch_size,
                collate_fn=test_set.collate,
                shuffle=False,
                num_workers=0,
            ),
        }
        return data_loader
