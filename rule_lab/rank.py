"""Exact single-predictor ordinal rules and a shallow decision tree comparator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class RankRule:
    column: int | None
    direction: int
    cuts: tuple[float, float] | None
    fallback: int | None = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.column is None:
            return np.full(len(x), self.fallback, dtype=int)
        level = np.searchsorted(self.cuts, x[:, self.column], side="right")
        return level if self.direction == 1 else 2 - level


def fit_rule(x: np.ndarray, rank: np.ndarray) -> RankRule:
    """Optimise three nonempty intervals over all columns, both directions and all cuts.

    For left, middle and right prefix counts L, M, R, the number correct
    after two cut positions i < j is L[i] - M[i] + M[j] - R[j] + R[n].
    A running maximum over i removes the quadratic search over cut pairs.
    """
    n = len(x)
    if n == 0 or len(rank) != n or not np.isin(rank, (0, 1, 2)).all():
        raise ValueError("Expected observed ranks 0, 1 or 2")
    fallback = int(np.bincount(rank).argmax())
    best = RankRule(None, 0, None, fallback)
    if n < 3:
        return best
    order = np.argsort(x, axis=0, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=0)
    labels = rank[order]
    legal = sorted_x[:-1] < sorted_x[1:]
    prefix = [(labels == k).cumsum(axis=0) for k in range(3)]
    best_score = -1
    for direction, left, right in ((1, 0, 2), (-1, 2, 0)):
        first = np.where(legal, prefix[left][:-1] - prefix[1][:-1], -4 * n)
        second = prefix[1][1:-1] - prefix[right][1:-1] + prefix[right][-1]
        scores = np.maximum.accumulate(first, axis=0)[:-1] + second
        scores = np.where(legal[1:], scores, -4 * n)
        col, j0 = np.unravel_index(scores.T.argmax(), scores.T.shape)
        score = int(scores[j0, col])
        if score <= best_score:
            continue
        j = int(j0 + 1)
        i = int(first[:j, col].argmax())
        cuts = tuple(float((sorted_x[t, col] + sorted_x[t + 1, col]) / 2) for t in (i, j))
        best = RankRule(int(col), direction, cuts)
        best_score = score
    return best


@dataclass(frozen=True)
class RankBank:
    rules: dict[int, RankRule]
    trees: dict[int, DecisionTreeClassifier]

    def predict(self, x: np.ndarray, route: np.ndarray, *, tree: bool = False) -> np.ndarray:
        predictions = np.empty(len(x), dtype=int)
        if len(route) != len(x) or not np.isin(route, list(self.rules)).all():
            raise ValueError("Each query needs a route learned from training")
        for c, rule in self.rules.items():
            mask = route == c
            if np.any(mask):
                model = self.trees[c] if tree else rule
                predictions[mask] = model.predict(x[mask])
        return predictions


def fit_rank(x: np.ndarray, clan: np.ndarray, rank: np.ndarray) -> RankBank:
    rules, trees = {}, {}
    for label in np.unique(clan):
        rows = clan == label
        rules[int(label)] = fit_rule(x[rows], rank[rows])
        tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=0)
        trees[int(label)] = tree.fit(x[rows], rank[rows])
    return RankBank(rules, trees)
