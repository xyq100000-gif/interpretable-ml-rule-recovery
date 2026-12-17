"""Two-feature clan prediction. Every fitted statistic comes from the supplied rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .folds import Folds

K_GRID = (1, 3, 5, 7, 9)
MAX_CORRELATION = 0.95
Pair = tuple[int, int]


def select_pair(x: np.ndarray, clan: np.ndarray, guard: bool) -> Pair:
    """Rank by between-clan over within-clan variation, with an optional redundancy check."""
    if x.ndim != 2 or x.shape[1] < 2 or x.shape[0] != len(clan):
        raise ValueError("Expected at least two predictors and matching labels")
    mean = x.mean(axis=0)
    between = np.zeros(x.shape[1])
    within = np.zeros_like(between)
    for label in np.unique(clan):
        group = x[clan == label]
        centre = group.mean(axis=0)
        between += len(group) * (centre - mean) ** 2
        within += ((group - centre) ** 2).sum(axis=0)
    order = np.argsort(-between / (within + 1e-12), kind="stable")
    first, second = map(int, order[:2])
    if guard:
        a = x[:, first] - mean[first]
        for col in order[1:]:
            b = x[:, col] - mean[col]
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm > 0 and abs(a @ b) < MAX_CORRELATION * norm:
                return first, int(col)
    return first, second


@dataclass(frozen=True)
class Scale:
    centre: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scale:
        sd = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(sd > 0, sd, 1.0))

    def apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.centre) / self.spread


def votes(
    train: np.ndarray, labels: np.ndarray, query: np.ndarray, ks: tuple[int, ...] = K_GRID
) -> np.ndarray:
    """Return one prediction column per k. Resolve vote ties by distance then label."""
    if not ks or min(ks) < 1 or max(ks) > len(train):
        raise ValueError("Invalid neighbour count")
    squared = cdist(query, train, metric="sqeuclidean")
    close = np.argsort(squared, axis=1, kind="stable")[:, : max(ks)]
    distance = np.take_along_axis(squared, close, axis=1)
    classes = np.unique(labels)
    indicators = labels[close, None] == classes
    idx = np.asarray(ks) - 1
    counts = indicators.cumsum(axis=1)[:, idx]
    sums = (indicators * distance[:, :, None]).cumsum(axis=1)[:, idx]
    tied = counts == counts.max(axis=2, keepdims=True)
    winner = np.where(tied, sums, np.inf).argmin(axis=2)
    return classes[winner]


@dataclass(frozen=True)
class ClanModel:
    pair: Pair
    scale: Scale
    train: np.ndarray
    labels: np.ndarray
    k: int

    def predict(self, x: np.ndarray) -> np.ndarray:
        query = self.scale.apply(x[:, self.pair])
        return votes(self.train, self.labels, query, (self.k,))[:, 0]

    def centroids(self, x: np.ndarray) -> np.ndarray:
        classes = np.unique(self.labels)
        centres = np.stack([self.train[self.labels == c].mean(axis=0) for c in classes])
        distance = cdist(self.scale.apply(x[:, self.pair]), centres)
        return classes[distance.argmin(axis=1)]


def fit_clan(x: np.ndarray, clan: np.ndarray, inner: Folds, guard: bool) -> ClanModel:
    correct = np.zeros(len(K_GRID), dtype=int)
    for fit, valid in inner:
        sub, target = x[fit], clan[fit]
        cols = select_pair(sub, target, guard)
        scale = Scale.fit(sub[:, cols])
        predictions = votes(scale.apply(sub[:, cols]), target, scale.apply(x[valid][:, cols]))
        correct += (predictions == clan[valid, None]).sum(axis=0)
    best = K_GRID[int(correct.argmax())]
    pair = select_pair(x, clan, guard)
    scale = Scale.fit(x[:, pair])
    return ClanModel(pair, scale, scale.apply(x[:, pair]), clan, best)
