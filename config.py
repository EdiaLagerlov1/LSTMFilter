"""Global hyperparameters and constants."""

# Signal
FREQS        = [1, 3, 5, 7]   # Hz
N_FREQS      = len(FREQS)
FS           = 1000            # sample rate
DURATION     = 10              # seconds
N_SAMPLES    = FS * DURATION   # 10,000

# Seeds
PARAM_SEED = 42   # amplitudes & phases — fixed once
SEED_TRAIN = 1    # noise seed for training set
SEED_TEST  = 2    # noise seed for test set (different sequence, same std)

# Model
INPUT_SIZE  = N_FREQS + 2      # noisy_value + time + one_hot (6)
HIDDEN_SIZE = 256
NUM_LAYERS  = 2
OUTPUT_SIZE = 1

# Training
BATCH_SIZE = 256
EPOCHS     = 100
LR         = 5e-4

# Paths
LOG_DIR    = "logs"
OUTPUT_DIR = "outputs"
