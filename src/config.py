#!/usr/bin/env python3
from pathlib import Path

MODEL_NAME = "PRR_edRVFL"

PROCESS_DATA_DIR = Path("./Process_data")
RESULTS_DIR = Path("./Results") / MODEL_NAME

DATA_INVENTORY_DIR = RESULTS_DIR / "_data_inventory"
HYPERPARAM_DIR = RESULTS_DIR / "Hyperparameters"

TARGET_COL = "Load_Demand_MW"

SPLITS = ["train", "val", "test"]

RANDOM_SEED = 42

# Forecasting setup already used during preprocessing.
T_LOOKBACK = 96
H_HORIZON = 6
STRIDE = 6

# Feature construction settings for the prototype-routed edRVFL pipeline.
# The raw X arrays remain [N, 96, F]. These utilities build compact features
# for clustering, prototype routing, and random-feature regression.
USE_FLATTENED_FEATURES = True
USE_STAT_FEATURES = True
USE_FFT_FEATURES = True
FFT_TOP_K = 8

# Small numerical stabilizers.
EPS = 1e-8
