# L51 — LSTM Frequency Extraction

An LSTM model that receives a noisy mixed signal and extracts a single pure sinusoidal component at a requested frequency. Trained and evaluated on 4 frequencies: 1, 3, 5, 7 Hz.

---

## Results

| Frequency | MSE     | MAE     | R²     |
|-----------|---------|---------|--------|
| 1 Hz      | 0.00121 | 0.02331 | 0.9980 |
| 3 Hz      | 0.00140 | 0.02817 | 0.9971 |
| 5 Hz      | 0.02003 | 0.10166 | 0.9694 |
| 7 Hz      | 0.00572 | 0.05870 | 0.9902 |

**Overall: PASS — R² > 0.90 for all 4 frequencies**

---

## Setup

```bash
pip install torch numpy matplotlib
```

---

## Usage

```bash
python main.py
```

On first run, trains from scratch and saves `best_model.pt` + `losses.json`.  
On subsequent runs, loads the saved checkpoint and skips training.

---

## File Structure

```
L51/
├── config.py      # hyperparameters and constants
├── signals.py     # signal generation (sine, mixed, noisy)
├── dataset.py     # dataset building, one-hot encoding, DataLoader
├── model.py       # LSTMExtractor class
├── train.py       # training loop with TBPTT
├── evaluate.py    # MSE / MAE / R² per frequency
├── plots.py       # learning curve, pred vs true, residuals, metrics bar
├── extras.py      # FFT spectrum, noise robustness, animations
├── main.py        # entry point
├── best_model.pt  # saved model weights
└── losses.json    # train/test loss history
```

---

## Model

| Parameter     | Value |
|---------------|-------|
| Architecture  | LSTM  |
| Input size    | 6 (noisy value + time + one-hot ×4) |
| Hidden size   | 256   |
| Layers        | 2     |
| Dropout       | 0.1   |
| Input norm    | LayerNorm |
| Total params  | 796,941 |

**Training:**

| Hyperparameter | Value |
|----------------|-------|
| Optimizer      | Adam, LR=5e-4 |
| LR Scheduler   | ReduceLROnPlateau (patience=8, factor=0.5) |
| Loss           | MSE |
| Batch size     | 256 |
| Epochs         | 100 |
| TBPTT chunk    | 100 steps |

Hidden state `(h, c)` is preserved across time steps within each frequency sequence and reset between frequencies.

---

## Outputs

```
outputs/
├── learning_curve.png       # train vs test MSE over epochs
├── pred_vs_true_*.png       # predicted vs true per frequency (×4)
├── residuals.png            # ŷ − y over time per frequency
├── metrics_bar.png          # MSE / MAE / R² grouped by frequency
├── fft_spectrum.png         # FFT: noisy vs LSTM output vs pure target
├── noise_robustness.png     # R² vs noise std (0.05–2.0)
└── animation_*hz.gif        # LSTM prediction building over time (×4)
```

---

## Signal Design

- **Frequencies:** 1, 3, 5, 7 Hz
- **Mixed input:** `S(t) = (1/4) · Σ A_i · sin(2π·f_i·t + φ_i)` with per-sample amplitude/phase noise
- **Target:** pure `sin(2π·f_i·t)` — no amplitude, no phase
- **Train set:** Seed #1 | **Test set:** Seed #2 (same std, different noise sequence)
- Generalization is confirmed: `MSE_train=0.0067` vs `MSE_test=0.0071`
