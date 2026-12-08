# Deliberately very simple 1D CNN for seizure detection baseline model.
# Trained on CHB-MIT dataset (BIDS format), evaluated on the other SzCORE datasets.
# Uses the same preprocessed .pkl files as the logistic regression baseline.

# Based on CNN training code from Lab 8.


import argparse
import os
import pickle
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_curve
from constants import *


SCALE = 100.0  # raw signal is in uV; divided by this inside the model (as in the EEGMamba pipeline)
BATCH_SIZE = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# using hyperparameter values from lab 8
optimizer_kwargs = dict(
    lr=1e-4,
    weight_decay=1e-3,
)
NUM_EPOCHS = 5
START_TIME = time.time()


def log(msg):
    """ Prints a message with the elapsed time; flushed so it shows up immediately in logs. """
    print(f"[{time.time() - START_TIME:6.0f}s] {msg}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Train a basic 1D CNN on preprocessed EEG files.")
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to directory containing preprocessed .pkl files from EEG data.")
    parser.add_argument("-o", "--out_dir", required=True, help="Path to output directory to save model to.")
    args = parser.parse_args()
    return args


class Scale(torch.nn.Module):
    """ Divides the input by a constant, so the scaling is part of the model and not repeated at prediction time. """
    def forward(self, x):
        return x / SCALE


def get_cnn():
    model = torch.nn.Sequential(
        Scale(),
        # K = 13, S = 1
        torch.nn.Conv1d(NUM_CHANNELS, NUM_CHANNELS, kernel_size=13, padding=6),
        torch.nn.ReLU(),
        # K = 4, S = 4 (default value of S is K)
        torch.nn.AvgPool1d(4),
        torch.nn.Conv1d(NUM_CHANNELS, NUM_CHANNELS*2, kernel_size=13, padding=6),
        torch.nn.ReLU(),
        torch.nn.AvgPool1d(4),
        torch.nn.Conv1d(NUM_CHANNELS*2, NUM_CHANNELS*4, kernel_size=13, padding=6),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(NUM_CHANNELS*4, 1),  # output single number (logit) for prediction
    )
    return model


def train_epoch(model, optimizer, scheduler, criterion, train_loader, desc, device):
    model.train()
    loss_history = []
    accuracy_history = []
    log_every = max(1, len(train_loader) // 10)  # log about 10 times per epoch
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # accuracy of this batch; logit > 0 means probability > 0.5
        accuracy_float = (output > 0).float().eq(target).sum().item() / len(data)
        loss_float = loss.item()
        loss_history.append(loss_float)
        accuracy_history.append(accuracy_float)
        if batch_idx % log_every == 0:
            log(
                f"{desc} batch {batch_idx}/{len(train_loader)} "
                f"batch_loss={loss_float:0.2e} "
                f"batch_acc={accuracy_float:0.3f} "
                f"lr={scheduler.get_last_lr()[0]:0.3e}"
            )
    return loss_history, accuracy_history


def train_model(dataset, y, train_idx, tag):
    """ Trains a fresh CNN on the given windows for a fixed number of epochs (no tuning, no early stopping). """
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    # weight for the seizure class, to counter class imbalance (like class_weight="balanced")
    n_pos = y[train_idx].sum()
    pos_weight = torch.tensor([(len(train_idx) - n_pos) / n_pos], dtype=torch.float32)

    model = get_cnn().to(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=len(train_loader) * NUM_EPOCHS,
    )
    for epoch in range(1, NUM_EPOCHS + 1):
        desc = f"[{tag}] epoch {epoch}/{NUM_EPOCHS}"
        loss_history, accuracy_history = train_epoch(model, optimizer, scheduler, criterion, train_loader, desc, device)
        log(f"{desc} finished: mean_loss={np.mean(loss_history):0.4f} mean_acc={np.mean(accuracy_history):0.3f}")
    return model


def predict_probs(model, dataset, idx):
    """ Seizure probabilities for the given windows. """
    model.eval()
    probs = []
    with torch.no_grad():
        for data, _ in DataLoader(Subset(dataset, idx), batch_size=BATCH_SIZE):
            probs.append(torch.sigmoid(model(data.to(device))).cpu().numpy()[:, 0])
    return np.concatenate(probs)


def find_threshold(dataset, y, groups):
    """ Subject-wise K-fold cross-validation: out-of-fold probabilities -> threshold that maximizes window-level F1. """
    oof_probs = np.empty(len(y))
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=N_FOLDS).split(y, y, groups), start=1):
        log(f"threshold CV fold {fold}/{N_FOLDS}: {len(train_idx)} train windows, {len(test_idx)} held-out windows")
        model = train_model(dataset, y, train_idx, f"fold {fold}/{N_FOLDS}")
        oof_probs[test_idx] = predict_probs(model, dataset, test_idx)
    # undo the background subsampling done in preprocess.py so precision reflects real prevalence
    weights = np.where(y == 1, 1.0, 1.0 / BACKGROUND_KEEP)
    precision, recall, thresholds = precision_recall_curve(y, oof_probs, sample_weight=weights)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = np.argmax(f1[:-1])  # the last precision/recall point has no threshold
    log(f"Best threshold: {thresholds[best]:.4f}\tPrecision: {precision[best]:.3f}\tSensitivity: {recall[best]:.3f}\tF1 score: {f1[best]:.3f}")
    return float(thresholds[best])


def main():
    args = parse_args()
    data_dir = args.in_dir
    torch.manual_seed(0)

    pkl_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".pkl"))
    n = len(pkl_files)
    tx = np.empty((n, NUM_CHANNELS, FREQ * SEGMENT_DUR), dtype=np.float32)  # initialize empty data matrix
    y = np.empty(n, dtype=np.int64)  # initialize labels vector

    for i,f in enumerate(pkl_files):
        with open(os.path.join(data_dir, f), "rb") as fh:
            record = pickle.load(fh)
        # keep X as a (NUM_CHANNELS x FREQ*SEGMENT_DUR) matrix (not flattened), as the CNN expects
        tx[i] = np.asarray(record["X"], dtype=np.float32)
        y[i] = record["y"]
        if (i + 1) % 5000 == 0:
            log(f"loaded {i + 1}/{n} files")

    log(f"data shape: {tx.shape}, labels shape: {y.shape}, seizure windows: {y.sum()}")
    dataset = TensorDataset(torch.from_numpy(tx), torch.from_numpy(y.astype(np.float32)).unsqueeze(1))

    # choose the decision threshold with subject-wise K-fold cross-validation
    groups = np.array([f.split("_")[0] for f in pkl_files])  # subject id from file name, e.g. "sub-01"
    threshold = find_threshold(dataset, y, groups)

    # final model on all data
    log("training final model on all windows")
    model = train_model(dataset, y, np.arange(n), "final")

    # output model so it can be loaded later to do prediction/evaluation
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "cnn_chbmit.pth")
    torch.save(
        {"state_dict": model.state_dict(), "channels": CHANNELS, "fs": FREQ, "window_s": SEGMENT_DUR, "threshold": threshold},
        model_path,
    )
    log(f"Saved model with threshold {threshold:.4f} to {model_path}")

    # Evaluation approach follows the SzCORE framework:
    # Train on one dataset (CHB-MIT), test on all other datasets in the benchmark.


if __name__ == "__main__":
    main()