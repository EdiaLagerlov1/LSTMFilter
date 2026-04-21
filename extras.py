"""
Extra visualizations:
  1. FFT spectrum comparison (noisy vs LSTM output vs pure)
  2. Noise robustness curve (R² vs noise std)
  3. Animation of LSTM prediction building over time
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch
import os
import logging

from config import FREQS, N_FREQS, N_SAMPLES, DURATION, FS, SEED_TEST, OUTPUT_DIR, LOG_DIR
from signals import build_signals, AMPLITUDES, PHASES
from dataset import ONE_HOT

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "extras.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

t_axis = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)


# ── helpers ───────────────────────────────────────────────────────────────────

def _predict_seq(model, mixed, freq_idx, device):
    """Run model sequentially for one frequency, preserve hidden state."""
    oh = ONE_HOT[freq_idx]
    model.eval()
    hidden, preds = None, []
    with torch.no_grad():
        for j in range(N_SAMPLES):
            feat = np.concatenate([[mixed[j]], [t_axis[j]], oh]).astype(np.float32)
            x = torch.tensor(feat).unsqueeze(0).unsqueeze(0).to(device)
            lstm_out, hidden = model(x, hidden)
            preds.append(model.fc(lstm_out[:, -1, :]).item())
    return np.array(preds, dtype=np.float32)


def _r2(true, pred):
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ── 1. FFT Spectrum ───────────────────────────────────────────────────────────

def plot_fft(model, device="cpu"):
    """FFT of noisy mixed signal vs LSTM output vs pure target — one plot per freq."""
    t, mixed, targets = build_signals(SEED_TEST)
    freqs_axis = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("FFT Spectrum: Noisy vs LSTM Output vs Pure Target", fontsize=13)

    for ax, (i, f) in zip(axes.flat, enumerate(FREQS)):
        pred = _predict_seq(model, mixed, i, device)
        true = targets[i]

        fft_noisy = np.abs(np.fft.rfft(mixed)) / N_SAMPLES
        fft_pred  = np.abs(np.fft.rfft(pred))  / N_SAMPLES
        fft_pure  = np.abs(np.fft.rfft(true))  / N_SAMPLES

        ax.plot(freqs_axis, fft_noisy, color="lightgray", linewidth=1,
                label="Noisy mixed", zorder=1)
        ax.plot(freqs_axis, fft_pure,  color="blue",  linewidth=2,
                label="Pure target", zorder=3)
        ax.plot(freqs_axis, fft_pred,  color="red",   linewidth=1.5,
                linestyle="--", label="LSTM output", zorder=2)
        ax.axvline(f, color="green", linewidth=1, linestyle=":", alpha=0.7)
        ax.set_xlim(0, 15)
        ax.set_title(f"{f} Hz")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("Amplitude")
        ax.legend(fontsize=8)
        ax.grid(True)
        logger.info("FFT done for %d Hz", f)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fft_spectrum.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    print(f"  saved {path}")


# ── 2. Noise Robustness ───────────────────────────────────────────────────────

def plot_noise_robustness(model, device="cpu"):
    """R² per frequency as a function of noise std."""
    from signals import make_time_axis, make_pure_sinusoids, make_targets

    noise_levels = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
    t   = make_time_axis()
    pure_sinus = make_pure_sinusoids(t)
    targets    = make_targets(t)
    results    = {f: [] for f in FREQS}

    for std in noise_levels:
        rng   = np.random.default_rng(99)
        noise = rng.normal(0, std, size=N_SAMPLES).astype(np.float32)
        mixed = pure_sinus.mean(axis=0) + noise

        for i, f in enumerate(FREQS):
            pred = _predict_seq(model, mixed, i, device)
            r2   = _r2(targets[i], pred)
            results[f].append(r2)
            logger.info("robustness  std=%.2f  freq=%dHz  R2=%.4f", std, f, r2)

    fig, ax = plt.subplots(figsize=(9, 5))
    for f in FREQS:
        ax.plot(noise_levels, results[f], marker="o", label=f"{f} Hz")
    ax.axhline(0.9, color="red", linestyle="--", linewidth=1, label="R²=0.90 threshold")
    ax.set_xlabel("Noise std")
    ax.set_ylabel("R²")
    ax.set_title("Noise Robustness — R² vs Noise Level")
    ax.legend()
    ax.grid(True)

    path = os.path.join(OUTPUT_DIR, "noise_robustness.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    print(f"  saved {path}")


# ── 3. Animation ──────────────────────────────────────────────────────────────

def make_animation(model, device="cpu"):
    """Animate LSTM prediction building step-by-step for each frequency."""
    t, mixed, targets = build_signals(SEED_TEST)
    FRAMES = 300   # animate first 300 samples

    for i, f in enumerate(FREQS):
        pred_full = _predict_seq(model, mixed, i, device)
        true_full = targets[i]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.set_xlim(0, t_axis[FRAMES - 1])
        ymin = min(true_full[:FRAMES].min(), pred_full[:FRAMES].min()) - 0.2
        ymax = max(true_full[:FRAMES].max(), pred_full[:FRAMES].max()) + 0.2
        ax.set_ylim(ymin, ymax)
        ax.set_title(f"LSTM Extraction — {f} Hz")
        ax.set_xlabel("Time [s]")
        ax.grid(True)

        line_true, = ax.plot([], [], color="blue",  linewidth=2,   label="Pure target")
        line_pred, = ax.plot([], [], color="red",   linewidth=1.5,
                             linestyle="--", label="LSTM output")
        ax.legend()

        def init():
            line_true.set_data([], [])
            line_pred.set_data([], [])
            return line_true, line_pred

        def update(frame):
            line_true.set_data(t_axis[:frame], true_full[:frame])
            line_pred.set_data(t_axis[:frame], pred_full[:frame])
            return line_true, line_pred

        ani  = animation.FuncAnimation(fig, update, frames=FRAMES,
                                       init_func=init, blit=True, interval=20)
        path = os.path.join(OUTPUT_DIR, f"animation_{f}hz.gif")
        ani.save(path, writer="pillow", fps=30)
        plt.close(fig)
        logger.info("saved animation %s", path)
        print(f"  saved {path}")


# ── entry point ───────────────────────────────────────────────────────────────

def run_all_extras(model, device="cpu"):
    print("\n── Extra 1: FFT Spectrum ──")
    plot_fft(model, device)

    print("\n── Extra 2: Noise Robustness ──")
    plot_noise_robustness(model, device)

    print("\n── Extra 3: Animations ──")
    make_animation(model, device)
