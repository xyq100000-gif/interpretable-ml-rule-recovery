"""The estimator has no access to held-out observations or generator metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clan import ClanModel, fit_clan
from .design import Sample
from .folds import INNER, folds
from .formula import FormulaModels, fit_formula
from .rank import RankBank, fit_rank


@dataclass(frozen=True)
class Fitted:
    plain: ClanModel
    guarded: ClanModel
    rank: RankBank
    score: FormulaModels
    majority: int
    mean: float

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        route = self.guarded.predict(x)
        return {
            "clan": route,
            "plain": self.plain.predict(x),
            "centroid": self.guarded.centroids(x),
            "majority": np.full(len(x), self.majority),
            "rank": self.rank.predict(x, route),
            "tree": self.rank.predict(x, route, tree=True),
            "formula": self.score.integer.predict(x),
            "ridge": self.score.ridge.predict(x),
            "mean": np.full(len(x), self.mean),
        }


def fit(sample: Sample, seed: int) -> Fitted:
    x, clan, rank, score = sample.x, sample.clan, sample.rank, sample.score
    if rank is None or score is None or not all(len(a) == len(x) for a in (clan, rank, score)):
        raise ValueError("Training requires complete, aligned outcomes")
    if not all(np.isfinite(a).all() for a in (x, clan, rank, score)):
        raise ValueError("Training data must be finite")
    inner = folds(clan, INNER, seed)
    return Fitted(
        plain=fit_clan(x, clan, inner, guard=False),
        guarded=fit_clan(x, clan, inner, guard=True),
        rank=fit_rank(x, clan, rank),
        score=fit_formula(x, score, inner),
        majority=int(np.bincount(clan).argmax()),
        mean=float(score.mean()),
    )
