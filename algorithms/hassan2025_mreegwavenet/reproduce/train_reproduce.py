import copy
import os
import numpy as np
import pandas as pd
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from tqdm import tqdm

from utils import *   # authors' upstream/utils.py (Dataset_tensor, create_epoch_dataset, split_dataset)


def get_device():
    if os.environ.get("MR_DEVICE"):
        return torch.device(os.environ["MR_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
NUM_WORKERS = 8 if DEVICE.type == "cuda" else 0 
PIN = DEVICE.type == "cuda"


class Trainer:
    def __init__(self, model, class_ratio, num_classes):
        self.Model = model
        self.class_ratio = class_ratio
        self.compiled = False
        self.tracker = {'train_tracker': [], 'val_tracker': []}

        # Class weights from class_ratio
        total = class_ratio + 1.0
        class_counts = np.array([class_ratio, 1.0])
        weights = torch.FloatTensor(total / (num_classes * class_counts)).to(DEVICE)
        self.loss_func = CrossEntropyLoss(weight=weights)
        print(f"Class weights: {weights.cpu().numpy()}")

    def compile(self, learning_rate):
        self.optimizer = Adam(self.Model.parameters(), lr=learning_rate)
        self.lr = learning_rate
        self.compiled = True

    def train(self, train_sz, train_ns, epochs, batch_size=32, patience=30, tr_val_ratio=0.7,
              directory='model.pt', loss_dir='loss.csv'):
        if not self.compiled:
            raise Exception("You need to compile the optimizer before training.")

        best_model = copy.deepcopy(self.Model)
        wait, best_epoch = 0, 0
        results = {'train_loss': [], 'val_loss': []}
        train_loss_tracker, val_loss_tracker = [], []

        self.Model.to(DEVICE)
        print(f"Training on {DEVICE}")
        loss_amplifier = 10000

        for epoch in range(1, epochs + 1):
            self.optimizer = Adam(self.Model.parameters(), lr=self.lr)   # as in the authors' code

            # epoch dataset: all seizure windows + resampled non-seizure, 70/30 split
            full_dataset = create_epoch_dataset(train_sz, train_ns, class_ratio=self.class_ratio)
            (train_data, train_label), (val_data, val_label) = split_dataset(dataset=full_dataset, train_size=tr_val_ratio)
            train_loader = torch.utils.data.DataLoader(
                Dataset_tensor(train_data, train_label), batch_size=batch_size,
                shuffle=True, pin_memory=PIN, num_workers=NUM_WORKERS)
            val_loader = torch.utils.data.DataLoader(
                Dataset_tensor(val_data, val_label), batch_size=batch_size,
                shuffle=False, pin_memory=PIN, num_workers=NUM_WORKERS)

            # training
            self.Model.train()
            train_loss_sum, total_train_samples = 0.0, 0
            for data, target in tqdm(train_loader, desc=f"Train Epoch {epoch}/{epochs}"):
                data, target = data.float().to(DEVICE), target.to(DEVICE)
                self.optimizer.zero_grad()
                pred, _, _ = self.Model(data)
                loss = self.loss_func(pred, target)
                loss.backward()
                self.optimizer.step()
                train_loss_sum += loss.item() * len(target)
                total_train_samples += len(target)
            final_train_loss = (train_loss_sum / total_train_samples) * loss_amplifier

            # validation
            self.Model.eval()
            val_loss_sum, total_val_samples = 0.0, 0
            with torch.no_grad():
                for data, target in tqdm(val_loader, desc=f"Valid Epoch {epoch}/{epochs}"):
                    data, target = data.float().to(DEVICE), target.to(DEVICE)
                    pred, _, _ = self.Model(data)
                    val_loss_sum += self.loss_func(pred, target).item() * len(target)
                    total_val_samples += len(target)
            final_val_loss = (val_loss_sum / total_val_samples) * loss_amplifier

            # loss log
            train_loss_tracker.append(final_train_loss)
            val_loss_tracker.append(final_val_loss)
            results['train_loss'].append(round(final_train_loss, 3))
            results['val_loss'].append(round(final_val_loss, 3))
            pd.DataFrame(results, index=range(1, epoch + 1)).to_csv(loss_dir, index_label='epoch')
            print(f"Epoch {epoch:03d} | Train Loss: {final_train_loss:.4f} | Val Loss: {final_val_loss:.4f}")

            # change 3: diagnostic, one training batch in eval mode (BatchNorm running stats)
            with torch.no_grad():
                d, t = next(iter(train_loader))
                p_, _, _ = self.Model(d.float().to(DEVICE))
                tr_eval = self.loss_func(p_, t.to(DEVICE)).item() * loss_amplifier
            print(f"          train batch in eval mode: {tr_eval:.4f}")

            # change 2: early stopping, best validation epoch kept from epoch 1
            if final_val_loss <= min(val_loss_tracker):
                best_model = copy.deepcopy(self.Model)
                torch.save(self.Model.state_dict(), directory)
                best_epoch, wait = epoch, 0
            else:
                wait += 1
            if wait >= patience:
                print(f"Early stopping triggered. Best epoch: {best_epoch}")
                break

        self.tracker['train_tracker'] = train_loss_tracker
        self.tracker['val_tracker'] = val_loss_tracker
        self.Model = copy.deepcopy(best_model)
        torch.save(self.Model.state_dict(), directory)
        return self.tracker