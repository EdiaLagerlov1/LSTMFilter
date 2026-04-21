"""Dataset building: one-hot encoding, X/y assembly, DataLoader."""

import logging
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from config import FREQS, N_FREQS, N_SAMPLES, BATCH_SIZE, LOG_DIR
from signals import build_signals

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "dataset.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# One-hot lookup
ONE_HOT = np.eye(N_FREQS, dtype=np.float32)


def _one_hot(freq_idx: int) -> np.ndarray:
    return ONE_HOT[freq_idx]


def build_xy(seed: int):
    """
    Build X and y arrays for a given seed.

    X shape: (N_FREQS * N_SAMPLES, 1, 6)
        features = [noisy_value, time, one_hot × 4]
    y shape: (N_FREQS * N_SAMPLES, 1)

    Parameters
    ----------
    seed : int
    """
    t, mixed, targets = build_signals(seed)

    X_rows, y_rows = [], []
    for i in range(N_FREQS):
        oh = _one_hot(i)                        # (4,)
        for j in range(N_SAMPLES):
            feat = np.concatenate([[mixed[j]], [t[j]], oh])  # (6,)
            X_rows.append(feat)
            y_rows.append([targets[i, j]])

    X = np.array(X_rows, dtype=np.float32)      # (40000, 6)
    y = np.array(y_rows, dtype=np.float32)      # (40000, 1)
    X = X[:, np.newaxis, :]                     # (40000, 1, 6)

    logger.info("seed=%d  X=%s  y=%s", seed, X.shape, y.shape)
    logger.info("one-hot mapping: %s", {f: ONE_HOT[i].tolist() for i, f in enumerate(FREQS)})
    return X, y


class SignalDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_loader(seed: int, shuffle: bool) -> DataLoader:
    """Return a DataLoader for the given seed."""
    X, y = build_xy(seed)
    loader = DataLoader(SignalDataset(X, y), batch_size=BATCH_SIZE, shuffle=shuffle)
    logger.info("loader ready (seed=%d, shuffle=%s, batches=%d)", seed, shuffle, len(loader))
    return loader
