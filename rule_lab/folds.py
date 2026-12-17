"""Shared, stratified row partitions."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

OUTER = 4
INNER = 3
Folds = tuple[tuple[np.ndarray, np.ndarray], ...]


def folds(clan: np.ndarray, count: int, seed: int) -> Folds:
    if np.unique(clan, return_counts=True)[1].min() < count:
        raise ValueError("Each clan must have at least one row per fold")
    splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
    return tuple(splitter.split(np.zeros(len(clan)), clan))
