"""Training loop.

Strategy: build (seq_len, features) tensors for each frequency, then train
with TBPTT chunks so the LSTM sees consecutive time steps in order.
"""

import logging
import os
import torch
import torch.nn as nn
import numpy as np
from config import EPOCHS, N_SAMPLES, N_FREQS, LOG_DIR

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "train.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

CHUNK = 100   # TBPTT chunk length


def _build_tensors(mixed, targets, t_axis, one_hot_matrix, device):
    """
    For each frequency build X (N_SAMPLES, 6) and y (N_SAMPLES, 1).
    Returns list of (X_tensor, y_tensor) per frequency.
    """
    seqs = []
    for i in range(N_FREQS):
        oh = np.tile(one_hot_matrix[i], (N_SAMPLES, 1))           # (N_SAMPLES, 4)
        X  = np.concatenate([
            mixed[:, None],   # (N_SAMPLES, 1)
            t_axis[:, None],  # (N_SAMPLES, 1)
            oh                # (N_SAMPLES, 4)
        ], axis=1).astype(np.float32)                              # (N_SAMPLES, 6)
        y  = targets[i, :, None].astype(np.float32)               # (N_SAMPLES, 1)
        seqs.append((
            torch.tensor(X, device=device),
            torch.tensor(y, device=device),
        ))
    return seqs


def _run_epoch(model, seqs, criterion, optimizer, training: bool):
    model.train() if training else model.eval()
    total_loss, total_n = 0.0, 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X, y in seqs:                          # X: (N_SAMPLES, 6)
            hidden = None
            for start in range(0, N_SAMPLES, CHUNK):
                xc = X[start:start+CHUNK].unsqueeze(0)   # (1, chunk, 6)
                yc = y[start:start+CHUNK]                 # (chunk, 1)

                out, hidden = model(xc, hidden)           # out: (1, chunk, HIDDEN_SIZE)
                pred = model.fc(out.squeeze(0))           # (chunk, 1)
                hidden = (hidden[0].detach(), hidden[1].detach())

                loss = criterion(pred, yc)
                total_loss += loss.item() * len(yc)
                total_n    += len(yc)

                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

    return total_loss / total_n


def train(model, train_signals, test_signals, t_axis, one_hot_matrix, optimizer, device="cpu"):
    criterion = nn.MSELoss()
    model.to(device)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=8, factor=0.5, min_lr=1e-5
    )
    mixed_tr, targets_tr = train_signals
    mixed_te, targets_te = test_signals

    seqs_tr = _build_tensors(mixed_tr, targets_tr, t_axis, one_hot_matrix, device)
    seqs_te = _build_tensors(mixed_te, targets_te, t_axis, one_hot_matrix, device)

    best_loss   = float("inf")
    best_state  = None
    train_losses, test_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        tr = _run_epoch(model, seqs_tr, criterion, optimizer, True)
        te = _run_epoch(model, seqs_te, criterion, None,      False)
        scheduler.step(te)
        train_losses.append(tr)
        test_losses.append(te)

        # save best weights
        if te < best_loss:
            best_loss  = te
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        logger.info("epoch=%d  train_mse=%.6f  test_mse=%.6f", epoch, tr, te)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{EPOCHS}  train={tr:.6f}  test={te:.6f}")

    # restore best
    model.load_state_dict(best_state)
    print(f"Restored best model (test_mse={best_loss:.6f})")
    return train_losses, test_losses
