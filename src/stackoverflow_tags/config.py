"""Paramètres du projet, regroupés à un seul endroit."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "stackoverflow_posts.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
# Surchargeable par variable d'environnement (utile dans Docker)
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ARTIFACTS_DIR / "model.joblib"))

SEED = 42
MIN_TAG_COUNT = 20   # on ne garde que les tags avec au moins 20 occurrences
TEST_SIZE = 0.20     # part du jeu complet réservée au test
VAL_SIZE = 0.15      # part de train+val réservée à la validation

# Grille de recherche (identique au notebook 01)
C_GRID = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50]
THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.025), 3)
