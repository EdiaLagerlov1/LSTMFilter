# PRD — LSTM Frequency Extraction Exercise

## 1. Objective

Build an LSTM-based model that receives a noisy mixed signal and extracts
a single pure sinusoidal component at a requested frequency.

The model must generalize to unseen noise levels (train noise ≠ test noise),
demonstrating that it learned the underlying signal — not the noise pattern.

---

## 2. Signal Parameters (fixed once, shared across all sets)

| Parameter     | Value                              |
|---------------|------------------------------------|
| Frequencies   | 1, 3, 5, 7 Hz                      |
| Amplitudes    | `U(0.8, 1.2)` — sampled once, fixed |
| Phases        | `U(0, 2π)` — sampled once, fixed   |
| Duration      | 10 seconds                         |
| Sample rate   | 1000 Hz                            |
| Total samples | 10,000 per signal                  |
| Random seed   | 42 (for reproducibility)           |

Each pure sinusoid:
```
s_f(t) = A_f · sin(2π · f · t + φ_f)
```

Mixed signal (no noise):
```
mixed(t) = s_1(t) + s_3(t) + s_5(t) + s_7(t)
```

---

## 3. Dataset

### 3.1 Noisy Signals

| Set   | Noise distribution      | Noise std |
|-------|-------------------------|-----------|
| Train | `N(0, σ_train)`         | 0.5       |
| Test  | `N(0, σ_test)`          | 0.8       |

```
noisy(t) = mixed(t) + ε,    ε ~ N(0, σ)
```

### 3.2 Sample Structure

Each row in the dataset corresponds to one time step for one target frequency.

| Feature         | Description                        | Size |
|-----------------|------------------------------------|------|
| noisy_value     | noisy signal at time t             | 1    |
| time            | normalized time t ∈ [0, 10]        | 1    |
| one_hot_freq    | which frequency to extract         | 4    |
| **Total input** |                                    | **6** |
| **Output y**    | pure sine value `s_f(t)`           | **1** |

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
| Hidden size  | 64                           |
| Num layers   | 2                            |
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
| Learning rate  | 1e-3        |
| Batch size     | 256         |
| Epochs         | 30          |
| Shuffle        | True (train only) |

---

## 6. File Structure

```
L51/
├── prd.md
├── config.py          # all hyperparameters and constants
├── signals.py         # signal generation (sine, mixed, noisy)
├── dataset.py         # dataset building, one-hot, DataLoader
├── model.py           # LSTMExtractor class
├── train.py           # training loop, logging
├── evaluate.py        # metrics (MSE, MAE, R²) per frequency
├── plots.py           # all matplotlib figures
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

All graphs saved to `outputs/` as PNG files.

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
└── metrics_bar.png

logs/
├── signals.log
├── dataset.log
├── train.log
├── evaluate.log
└── plots.log
```

---

## 10. Success Criteria

The exercise is considered successful if:
1. R² > 0.90 on test set for **all 4 frequencies**
2. Residuals appear as white noise (no periodic structure)
3. Learning curve converges without overfitting
4. Model trained on noise std=0.5 generalizes to noise std=0.8
