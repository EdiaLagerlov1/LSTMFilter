"""Signal generation: fixed-parameter sinusoids + Gaussian noise, pure targets."""

import logging
import os
import numpy as np
from config import FREQS, N_FREQS, DURATION, N_SAMPLES, LOG_DIR, PARAM_SEED

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "signals.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── Fixed signal parameters (sampled once, shared by train & test) ─────────
_rng_params  = np.random.default_rng(PARAM_SEED)
AMPLITUDES   = _rng_params.uniform(0.8, 1.2, size=N_FREQS).astype(np.float32)
PHASES       = _rng_params.uniform(0, 2 * np.pi, size=N_FREQS).astype(np.float32)
NOISE_STD    = 0.5

logger.info("AMPLITUDES: %s", AMPLITUDES.tolist())
logger.info("PHASES:     %s", PHASES.tolist())


def make_time_axis() -> np.ndarray:
    return np.linspace(0, DURATION, N_SAMPLES, endpoint=False).astype(np.float32)


def make_pure_sinusoids(t: np.ndarray) -> np.ndarray:
    """
    Pure sinusoids with fixed A and phi.
    Returns shape (N_FREQS, N_SAMPLES).
    """
    sinus = np.zeros((N_FREQS, N_SAMPLES), dtype=np.float32)
    for i, f in enumerate(FREQS):
        sinus[i] = AMPLITUDES[i] * np.sin(2 * np.pi * f * t + PHASES[i])
    return sinus


def make_mixed_signal(sinus: np.ndarray, seed: int) -> np.ndarray:
    """
    S(t) = (1/4) * Σ sinus_i(t)
    The "noise" comes from the random amplitude/phase per-sample variation.
    A small Gaussian term is added to make train/test sets differ by seed.
    Returns shape (N_SAMPLES,).
    """
    rng   = np.random.default_rng(seed)
    noise = rng.normal(0, 0.1, size=N_SAMPLES).astype(np.float32)
    mixed = sinus.mean(axis=0) + noise
    logger.info("seed=%d  mixed range: [%.4f, %.4f]", seed, mixed.min(), mixed.max())
    return mixed


def make_targets(t: np.ndarray) -> np.ndarray:
    """
    Target_i(t) = pure sinusoid component from the mixed signal (no noise).
    = A_i * sin(2*pi*f_i*t + phi_i)
    Returns shape (N_FREQS, N_SAMPLES).
    """
    return make_pure_sinusoids(t)


def build_signals(seed: int):
    """Return (t, mixed, targets) for a given noise seed."""
    t       = make_time_axis()
    sinus   = make_pure_sinusoids(t)
    mixed   = make_mixed_signal(sinus, seed)
    targets = make_targets(t)
    logger.info("build_signals done (seed=%d)", seed)
    return t, mixed, targets
