"""Loaders for the eight bundled datasets of Part 3 (sources and licences: data/README.md)."""
from pathlib import Path

import numpy as np
import pandas as pd

from random_forest import load_wbc

DATA = Path(__file__).resolve().parent / "data"
# name: (rows, features, classes), checked on every load
SHAPES = {"wbc": (683, 9, 2), "diabetes": (768, 8, 2), "sonar": (208, 60, 2), "ionosphere": (351, 34, 2),
          "glass": (214, 9, 6), "ecoli": (336, 7, 8), "vehicle": (846, 18, 4), "vowel": (990, 10, 11)}


def load(name):
    """Return (X, y) with float features and labels 0..K-1. "wbc distinct" drops repeated WBC rows."""
    if name == "wbc distinct":
        Xy = np.unique(np.column_stack(load("wbc")), axis=0)
        return Xy[:, :-1], Xy[:, -1].astype(int)
    if name == "wbc":
        X, y = load_wbc()
    else:
        raw = pd.read_csv(DATA / f"{name}.csv", header=None)
        X = raw.iloc[:, :-1].to_numpy(dtype=float)
        y = np.unique(raw.iloc[:, -1].astype(str), return_inverse=True)[1]
    shape = (*X.shape, len(np.unique(y)))
    if shape != SHAPES[name] or np.isnan(X).any():
        raise ValueError(f"{name}: expected {SHAPES[name]}, got {shape}")
    return X, y
