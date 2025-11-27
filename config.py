# config.py

import torch

# -- Project Settings
PROJECT_NAME = "CrossModalRetrieval"
OUTPUT_DIR = "outputs"  # Directory to save models and plots
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -- Data Settings
# NOTE: Update this path to your actual image directory
DATA_DIR = "D:\\item\\open-metric-learning\\image_data"
N_TRAIN_PAIRS = 220
N_VAL_PAIRS = 53

# -- Model Settings
BASE_MODEL = "vitb16_unicom"
LOCAL_SIZE = 40
EMBEDDING_DIM = 768
DROPOUT = 0.2

# -- Training Settings
EPOCHS = 15
LEARNING_RATE = 1e-4

# -- Dataloader Settings
# Sampler settings: n_labels * n_instances defines the batch size
N_LABELS = 10
N_INSTANCES = 10
# Set NUM_WORKERS to 0 for Windows, or a positive integer for Linux/macOS for faster data loading
NUM_WORKERS = 0

# -- Loss and Miner Settings
# Options: "CircleLoss", "TripletLossWithMiner"
LOSS_FN = "CircleLoss"
# Options: "MultiSimilarityMiner", "HardTripletsMiner"
MINER_FN = "MultiSimilarityMiner"

# CircleLoss parameters
CIRCLE_M = 0.25
CIRCLE_GAMMA = 256

# TripletLoss parameters
TRIPLET_MARGIN = 0.2