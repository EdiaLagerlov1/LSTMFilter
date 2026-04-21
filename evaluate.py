"""Compute MSE, MAE, R² per frequency on the test set."""

import logging
import os
import numpy as np
import torch
from config import FREQS, N_FREQS, N_SAMPLES, SEED_TEST, LOG_DIR
from signals import build_signals

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "evaluate.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def predict_frequency(model, mixed: np.ndarray, t: np.ndarray,
                      freq_idx: int, device: str) -> np.ndarray:
    """
    Run model sequentially for one frequency, preserving hidden state across steps.

    Returns predictions : ndarray shape (N_SAMPLES,)
    """
    from dataset import ONE_HOT
    oh = ONE_HOT[freq_idx]                            # (4,)
    model.eval()
    hidden = None
    preds = []

    with torch.no_grad():
        for j in range(N_SAMPLES):
            feat = np.concatenate([[mixed[j]], [t[j]], oh]).astype(np.float32)
            x = torch.tensor(feat).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,6)
            lstm_out, hidden = model(x, hidden)
            out = model.fc(lstm_out[:, -1, :])
            preds.append(out.item())

    return np.array(preds, dtype=np.float32)


def evaluate(model, device="cpu") -> dict:
    """
    Evaluate model on test set (SEED_TEST).

    Returns
    -------
    results : dict  {freq: {"mse": float, "mae": float, "r2": float,
                             "pred": ndarray, "true": ndarray}}
    """
    t, mixed, targets = build_signals(SEED_TEST)
    results = {}

    for i, f in enumerate(FREQS):
        pred = predict_frequency(model, mixed, t, i, device)
        true = targets[i]
        mse  = float(np.mean((pred - true) ** 2))
        mae  = float(np.mean(np.abs(pred - true)))
        r2   = _r2(true, pred)
        results[f] = {"mse": mse, "mae": mae, "r2": r2, "pred": pred, "true": true}
        logger.info("freq=%dHz  MSE=%.6f  MAE=%.6f  R2=%.4f", f, mse, mae, r2)
        print(f"  {f} Hz  |  MSE={mse:.6f}  MAE={mae:.6f}  R²={r2:.4f}")

    return results
