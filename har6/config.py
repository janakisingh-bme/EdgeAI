"""Paths and shared constants for the six-channel HAR benchmark."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "UCI HAR Dataset"
TRAIN_SIGNALS_DIR = DATASET_DIR / "train" / "Inertial Signals"
TEST_SIGNALS_DIR = DATASET_DIR / "test" / "Inertial Signals"

HAR6_DIR = PROJECT_ROOT / "har6"
RESULTS_DIR = HAR6_DIR / "results"
CACHE_DIR = HAR6_DIR / ".cache"
SMOKE_DIR = RESULTS_DIR / "smoke"
SWEEP_DIR = RESULTS_DIR / "sweep"
RUNS_DIR = RESULTS_DIR / "runs"
PLOTS_DIR = RESULTS_DIR / "plots"

# Six channels: gravity-bearing total acceleration + rotational body gyro.
CHANNELS = (
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
)

ACTIVITIES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)

NUM_CLASSES = len(ACTIVITIES)
WINDOW_LENGTH = 128
NUM_CHANNELS = len(CHANNELS)
STATS_DIM = 2 * NUM_CHANNELS  # per-channel mean + std over time

SITTING_INDEX = ACTIVITIES.index("SITTING")
STANDING_INDEX = ACTIVITIES.index("STANDING")

SEEDS = (42, 43, 44, 45, 46)
SWEEP_SEED = 42
VAL_SUBJECTS = 4

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
LABEL_SMOOTHING = 0.05
PARAM_LIMIT = 30_000
DROPOUT = 0.4

CALIBRATION_WINDOWS = 200
CALIBRATION_SEED = 123

# One shared weight for SITTING and STANDING, selected on validation only.
CLASS_WEIGHT_CANDIDATES = (1.0, 1.1, 1.2, 1.3)
DEFAULT_CLASS_WEIGHT = 1.1

# The validation-fitted logit bias is restricted to the two posture classes so
# that the improved variant tests the SITTING/STANDING boundary rather than a
# generic class prior.
BIAS_CLASSES = (SITTING_INDEX, STANDING_INDEX)

VARIANTS = ("baseline", "improved")
MODEL_NAMES = ("dws_cnn", "res_se_cnn", "cnn_gru", "dilated_tcn", "ms_dws_tcn")
# Architecture experiments are opt-in and do not alter the canonical benchmark.
EXPERIMENTAL_MODEL_NAMES = ("dws_cnn_residual", "dws_cnn_linear_bottleneck")
ALL_MODEL_NAMES = MODEL_NAMES + EXPERIMENTAL_MODEL_NAMES
