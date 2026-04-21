"""All matplotlib figures — saved to outputs/."""

import logging
import os
import numpy as np
import matplotlib.pyplot as plt
from config import FREQS, N_SAMPLES, DURATION, OUTPUT_DIR, LOG_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "plots.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

t_axis = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)
WINDOW = 300   # samples to show in detail plots


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)


def plot_learning_curve(train_losses, test_losses):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train MSE")
    ax.plot(test_losses,  label="Test MSE")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    ax.set_title("Learning Curve"); ax.legend(); ax.grid(True)
    _save(fig, "learning_curve.png")


def plot_pred_vs_true(results: dict):
    """One figure per frequency: Target, LSTM Output, mixed S as background."""
    from signals import build_signals
    from config import SEED_TEST
    _, mixed, _ = build_signals(SEED_TEST)

    for f, data in results.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_axis[:WINDOW], mixed[:WINDOW],
                color="lightgray", linewidth=1, label="S (noisy mixed)", zorder=1)
        ax.plot(t_axis[:WINDOW], data["true"][:WINDOW],
                linewidth=2, label="Target (pure)", zorder=3)
        ax.scatter(t_axis[:WINDOW], data["pred"][:WINDOW],
                   s=6, label="LSTM Output", zorder=2)
        ax.set_title(f"Frequency {f} Hz — Predicted vs True")
        ax.set_xlabel("Time [s]"); ax.legend(); ax.grid(True)
        _save(fig, f"pred_vs_true_{f}hz.png")


def plot_residuals(results: dict):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.suptitle("Residuals (ŷ − y) per Frequency")
    for ax, (f, data) in zip(axes.flat, results.items()):
        residuals = data["pred"] - data["true"]
        ax.plot(t_axis[:WINDOW], residuals[:WINDOW], linewidth=0.8)
        ax.axhline(0, color="red", linewidth=1, linestyle="--")
        ax.set_title(f"{f} Hz"); ax.set_xlabel("Time [s]"); ax.grid(True)
    plt.tight_layout()
    _save(fig, "residuals.png")


def plot_metrics_bar(results: dict):
    freqs  = [str(f) for f in results]
    mse    = [results[f]["mse"] for f in results]
    mae    = [results[f]["mae"] for f in results]
    r2     = [results[f]["r2"]  for f in results]
    x      = np.arange(len(freqs))
    width  = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, vals, label, color in zip(
        axes, [mse, mae, r2], ["MSE", "MAE", "R²"], ["steelblue", "coral", "seagreen"]
    ):
        ax.bar(x, vals, width=0.5, color=color)
        ax.set_xticks(x); ax.set_xticklabels([f"{f} Hz" for f in results])
        ax.set_title(label); ax.grid(axis="y")
    fig.suptitle("Metrics per Frequency (Test Set)")
    plt.tight_layout()
    _save(fig, "metrics_bar.png")
