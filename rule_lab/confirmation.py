"""Follow-up on unused simulation seeds. The earlier estimates stay unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from .clan import MAX_CORRELATION
from .design import BASE_SEED, INTERCEPT, N, SCENARIOS, SLOPES, Scenario, draw
from .formula import IntegerRule
from .pipeline import fit
from .report import estimate

TEST_IDS = range(10000, 10200)
TRAIN_N = 192


@dataclass(frozen=True)
class Alternatives:
    rule: IntegerRule
    groups: tuple[tuple[int, ...], ...]

    @property
    def count(self) -> int:
        return prod(map(len, self.groups))

    def includes(self, intercept: int, terms: dict[int, int]) -> bool:
        if self.rule.intercept != intercept or len(terms) != len(self.groups):
            return False
        return all(
            any(terms.get(col) == weight for col in group)
            for group, weight in zip(self.groups, self.rule.slopes)
        )

    def average(self, x: np.ndarray) -> np.ndarray:
        """Average all one-feature-per-group formulas without enumerating them."""
        if self.count == 1:
            return self.rule.predict(x)
        values = np.full(len(x), self.rule.intercept, dtype=float)
        for group, weight in zip(self.groups, self.rule.slopes):
            values += weight * x[:, group].mean(axis=1)
        return values


def alternatives(x: np.ndarray, rule: IntegerRule) -> Alternatives:
    """Use only training correlations. Raw substitutions require common measurement units."""
    centred = x - x.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    chosen = set()
    groups = []
    for col in rule.columns:
        numer = centred.T @ centred[:, col]
        cutoff = MAX_CORRELATION * norms * norms[col]
        group = {col} | set(map(int, np.flatnonzero((numer >= cutoff) & (cutoff > 0))))
        if group & chosen:
            # Overlapping groups cannot be substituted independently.
            return Alternatives(rule, tuple((j,) for j in rule.columns))
        groups.append(tuple(sorted(group)))
        chosen.update(group)
    return Alternatives(rule, tuple(groups))


def confirm_one(scenario: Scenario, replicate: int) -> dict[str, dict[str, float]]:
    """Use a single train/test split made independently of held-out outcomes."""
    generated = draw(scenario, replicate)
    data = generated.sample
    train = data.take(np.arange(TRAIN_N))
    model = fit(train, BASE_SEED + 10 * replicate + 1)
    score = model.score.integer
    options = alternatives(train.x, score)

    holdout = data.take(np.arange(TRAIN_N, N))
    truth = dict(zip(generated.truth.signals[6:8], SLOPES))
    exact = score.intercept == INTERCEPT and dict(zip(score.columns, score.slopes)) == truth
    results = {}
    for regime, matrix in (("ordinary", data.x), ("shifted", generated.shifted_x)):
        if matrix is None:
            continue
        x = matrix[TRAIN_N:]
        guesses = model.predict(x)
        rerouted = model.rank.predict(x, guesses["centroid"])
        results[regime] = {
            "knn_clan_accuracy": float(np.mean(guesses["clan"] == holdout.clan)),
            "centroid_clan_accuracy": float(np.mean(guesses["centroid"] == holdout.clan)),
            "knn_rank_accuracy": float(np.mean(guesses["rank"] == holdout.rank)),
            "centroid_rank_accuracy": float(np.mean(rerouted == holdout.rank)),
            "formula_exact": float(exact),
            "formula_in_set": float(options.includes(INTERCEPT, truth)),
            "mean_formulas": float(options.count),
            "formula_mae": float(np.abs(guesses["formula"] - holdout.score).mean()),
            "average_mae": float(np.abs(options.average(x) - holdout.score).mean()),
            "ridge_mae": float(np.abs(guesses["ridge"] - holdout.score).mean()),
        }
    return results


def confirmation() -> list[dict]:
    table = []
    for scenario in SCENARIOS:
        if scenario.null:
            continue
        rows = [confirm_one(scenario, i) for i in TEST_IDS]
        for regime in rows[0]:
            data = {key: np.array([row[regime][key] for row in rows]) for key in rows[0][regime]}
            table.append(
                {
                    "scenario": scenario.name,
                    "regime": regime,
                    "replicates": len(rows),
                    "train_n": TRAIN_N,
                    "test_n": N - TRAIN_N,
                    **{k: float(v.mean()) for k, v in data.items()},
                    **estimate(
                        data["centroid_rank_accuracy"] - data["knn_rank_accuracy"],
                        "rank_delta",
                        "rank_",
                    ),
                    **estimate(data["average_mae"] - data["formula_mae"], "mae_delta", "mae_"),
                }
            )
    return table
