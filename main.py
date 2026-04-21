"""Entry point — wires all components together."""

import os
import numpy as np
import torch
import torch.optim as optim
from config import SEED_TRAIN, SEED_TEST, LR, N_FREQS
from signals import build_signals
from dataset import ONE_HOT
from model import LSTMExtractor
from train import train
from evaluate import evaluate
from plots import (
    plot_learning_curve,
    plot_pred_vs_true,
    plot_residuals,
    plot_metrics_bar,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# deterministic training
torch.manual_seed(42)
np.random.seed(42)

# ── Data ──────────────────────────────────────────────────────────────────────
print("Building signals...")
t_axis,  mixed_tr, targets_tr = build_signals(SEED_TRAIN)
_,       mixed_te, targets_te = build_signals(SEED_TEST)

# ── Model ─────────────────────────────────────────────────────────────────────
model     = LSTMExtractor().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Train or Load ─────────────────────────────────────────────────────────────
CHECKPOINT = "best_model.pt"

if os.path.exists(CHECKPOINT):
    print(f"Loading saved model from {CHECKPOINT}...")
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    # load saved losses for plots
    import json
    with open("losses.json") as f:
        d = json.load(f)
    train_losses, test_losses = d["train"], d["test"]
else:
    print("\nTraining...")
    train_losses, test_losses = train(
        model,
        (mixed_tr, targets_tr),
        (mixed_te, targets_te),
        t_axis,
        ONE_HOT,
        optimizer,
        DEVICE,
    )
    torch.save(model.state_dict(), CHECKPOINT)
    import json
    with open("losses.json", "w") as f:
        json.dump({"train": train_losses, "test": test_losses}, f)
    print(f"Model saved to {CHECKPOINT}")

# ── Evaluate ──────────────────────────────────────────────────────────────────
print("\nEvaluating on test set...")
results = evaluate(model, DEVICE)

# ── Plots ─────────────────────────────────────────────────────────────────────
print("\nGenerating plots...")
plot_learning_curve(train_losses, test_losses)
plot_pred_vs_true(results)
plot_residuals(results)
plot_metrics_bar(results)
print("Plots saved to outputs/")

# ── Success check ─────────────────────────────────────────────────────────────
print("\n── Success Criteria ──")
all_pass = True
for f, data in results.items():
    ok = data["r2"] > 0.90
    status = "PASS" if ok else "FAIL"
    print(f"  {f} Hz  R²={data['r2']:.4f}  [{status}]")
    all_pass = all_pass and ok

print("\nOverall:", "PASS" if all_pass else "FAIL — see logs for details")

# ── Extras ────────────────────────────────────────────────────────────────────
from extras import run_all_extras
print("\nGenerating extra visualizations...")
run_all_extras(model, DEVICE)
