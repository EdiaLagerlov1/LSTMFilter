# PRD — LSTM Frequency Extraction Exercise

## 1. Objective

Build an LSTM-based model that receives a noisy mixed signal and extracts
a single pure sinusoidal component at a requested frequency.

The model must generalize to unseen noise sequences (same std, different seed),
demonstrating that it learned the underlying signal — not the noise pattern.

---

## 2. Signal Parameters

| Parameter     | Value                                          |
|---------------|------------------------------------------------|
| Frequencies   | 1, 3, 5, 7 Hz                                  |
| Amplitudes    | `A_i(t) ~ U(0.8, 1.2)` — **resampled per sample** |
| Phases        | `φ_i(t) ~ U(0, 2π)` — **resampled per sample**    |
| Duration      | 10 seconds                                     |
| Sample rate   | 1000 Hz                                        |
| Total samples | 10,000 per signal                              |

Each noisy sinusoid at time t:
```
Sinus_i^noisy(t) = A_i(t) · sin(2π · f_i · t + φ_i(t))
```

Mixed signal (system input):
```
S(t) = (1/4) · Σ Sinus_i^noisy(t)
```

---

## 3. Dataset

### 3.1 Noisy Signals

The noise is embedded in the amplitude and phase variation per sample (see Section 2).
Train and test sets use the **same std** but **different seeds**:

| Set   | Seed    | Samples |
|-------|---------|---------|
| Train | Seed #1 | 40,000  |
| Test  | Seed #2 | 40,000  |

### 3.2 Sample Structure

Each row in the dataset corresponds to one time step for one target frequency.

| Feature         | Description                        | Size |
|-----------------|------------------------------------|------|
| noisy_value     | noisy signal at time t             | 1    |
| time            | normalized time t ∈ [0, 10]        | 1    |
| one_hot_freq    | which frequency to extract         | 4    |
| **Total input** |                                    | **6** |
| **Output y**    | `Target_i(t) = sin(2π · f_i · t)` — no amplitude, no phase | **1** |

### 3.3 Dataset Size

```
4 frequencies × 10,000 time steps = 40,000 samples per set

X shape: (40,000, 1, 6)   # (samples, seq_len=1, features)
y shape: (40,000, 1)
```

### 3.4 One-Hot Encoding

| Frequency | Encoding     |
|-----------|--------------|
| 1 Hz      | [1, 0, 0, 0] |
| 3 Hz      | [0, 1, 0, 0] |
| 5 Hz      | [0, 0, 1, 0] |
| 7 Hz      | [0, 0, 0, 1] |

---

## 4. Model Architecture

### 4.1 LSTM

| Component    | Value                        |
|--------------|------------------------------|
| Input size   | 6                            |
| Hidden size  | 256                          |
| Num layers   | 2                            |
| Dropout      | 0.1 (between LSTM layers)    |
| LayerNorm    | Applied to input before LSTM |
| Sequence len | L = 1 (one sample per step)  |
| Output size  | 1 (pure sine value)          |

### 4.2 State Management

Hidden state `(h, c)` is preserved and passed between consecutive time steps
**within the same frequency sequence**. State is reset between frequencies.

```
t=0  → LSTM(x_0, h_0) → ŷ_0, h_1
t=1  → LSTM(x_1, h_1) → ŷ_1, h_2
...
```

### 4.3 Forward Pass

```
Input  x: (batch, 1, 6)
LSTM out:  (batch, 1, 64)
FC layer:  (batch, 1)  ← final prediction ŷ
```

---

## 5. Training Procedure

| Hyperparameter | Value       |
|----------------|-------------|
| Loss function  | MSE         |
| Optimizer      | Adam        |
| Learning rate  | 5e-4        |
| LR Scheduler   | ReduceLROnPlateau (patience=8, factor=0.5) |
| Batch size     | 256         |
| Epochs         | 100         |
| Shuffle        | True (train only) |
| TBPTT chunk    | 100 steps   |

---

## 6. File Structure

```
L51/
├── prd.md
├── config.py          # all hyperparameters and constants
├── signals.py         # signal generation (sine, mixed, noisy)
├── dataset.py         # dataset building, one-hot, DataLoader
├── model.py           # LSTMExtractor class
├── train.py           # training loop with TBPTT, logging
├── evaluate.py        # metrics (MSE, MAE, R²) per frequency
├── plots.py           # all matplotlib figures
├── extras.py          # FFT spectrum, noise robustness, animations
└── main.py            # entry point — ties everything together
```

Each file: max 150 lines, single responsibility.

---

## 7. Performance Evaluation

### 7.1 Metrics — per frequency

| Metric | Formula                                      | Success threshold |
|--------|----------------------------------------------|-------------------|
| MSE    | `mean((ŷ - y)²)`                             | < 0.05            |
| MAE    | `mean(|ŷ - y|)`                              | < 0.15            |
| R²     | `1 - SS_res / SS_tot`                        | > 0.90            |

All metrics computed separately on **test set** for each of the 4 frequencies.

### 7.2 Required Graphs

| # | Graph                        | Description                                          |
|---|------------------------------|------------------------------------------------------|
| 1 | Learning curve               | Train MSE vs Test MSE over epochs                    |
| 2 | Predicted vs True (×4)       | First 300 samples per frequency — overlay plot       |
| 3 | Residuals (×4)               | `ŷ - y` over time, should be centered near 0        |
| 4 | Metrics bar chart            | MSE / MAE / R² grouped by frequency                 |

### 7.3 Extra Visualizations

| # | Graph                        | Description                                          |
|---|------------------------------|------------------------------------------------------|
| 5 | FFT spectrum (×4)            | Noisy vs LSTM output vs pure target in frequency domain |
| 6 | Noise robustness curve       | R² per frequency vs noise std (0.05–2.0)             |
| 7 | Animations (×4)              | GIF of LSTM prediction building over first 300 steps |

All outputs saved to `outputs/` as PNG or GIF files.

---

## 8. Logging

Each module writes to its own log file under `logs/`:

| Module       | Log file              | Content                                  |
|--------------|-----------------------|------------------------------------------|
| signals.py   | logs/signals.log      | amplitudes, phases, noise std            |
| dataset.py   | logs/dataset.log      | shapes, one-hot mapping, split sizes     |
| train.py     | logs/train.log        | loss per epoch (train + test)            |
| evaluate.py  | logs/evaluate.log     | MSE / MAE / R² per frequency             |
| plots.py     | logs/plots.log        | saved file paths                         |
| extras.py    | logs/extras.log       | FFT, robustness, animation progress      |

---

## 9. Expected Outputs

```
outputs/
├── learning_curve.png
├── pred_vs_true_1hz.png
├── pred_vs_true_3hz.png
├── pred_vs_true_5hz.png
├── pred_vs_true_7hz.png
├── residuals.png
├── metrics_bar.png
├── fft_spectrum.png
├── noise_robustness.png
├── animation_1hz.gif
├── animation_3hz.gif
├── animation_5hz.gif
└── animation_7hz.gif

logs/
├── signals.log
├── dataset.log
├── train.log
├── evaluate.log
├── plots.log
└── extras.log
```

---

## 10. Success Criteria

The exercise is considered successful if:
1. R² > 0.90 on test set for **all 4 frequencies**
2. Residuals appear as white noise (no periodic structure)
3. Learning curve converges without overfitting
4. MSE_test ≈ MSE_train (generalization to unseen noise sequence)
