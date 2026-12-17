"""Paired response-law changes to test the limits of the integer prior."""

from __future__ import annotations

import numpy as np

from .design import BASE_SEED, INTERCEPT, SLOPES, Draw, Scenario, draw
from .folds import INNER, OUTER, folds
from .formula import fit_formula

PROFILES = {
    "fractional": (7.4, -2.6),
    "dense": (1.2, -2.2, 2.7, -1.4, 1.8, -2.4, 5.6, -2.6),
}
SHIFTED_INTERCEPT = 4.4


def responses(generated: Draw) -> dict[str, np.ndarray]:
    data, truth = generated.sample, generated.truth
    cols = truth.signals
    noise = data.score - (INTERCEPT + data.x[:, cols[-2:]] @ SLOPES)
    cases = {"integer": data.score}
    for name, profile in PROFILES.items():
        # Match population signal variance under independent standard normals.
        beta = np.asarray(profile) * (np.linalg.norm(SLOPES) / np.linalg.norm(profile))
        cases[name] = SHIFTED_INTERCEPT + data.x[:, cols[-len(beta) :]] @ beta + noise
    return cases


def sensitivity(replicate: int) -> dict[str, dict[str, float]]:
    generated = draw(Scenario("reference"), replicate)
    x, clan = generated.sample.x, generated.sample.clan
    seed = BASE_SEED + 10 * replicate
    outer = folds(clan, OUTER, seed)
    results = {}
    for law, y in responses(generated).items():
        predictions = {key: np.empty(len(y)) for key in ("integer", "refit", "ridge")}
        for i, (fit, valid) in enumerate(outer):
            inner = folds(clan[fit], INNER, seed + i + 1)
            models = fit_formula(x[fit], y[fit], inner)
            predictions["integer"][valid] = models.integer.predict(x[valid])
            predictions["ridge"][valid] = models.ridge.predict(x[valid])
            cols = models.integer.columns
            basis = np.column_stack((np.ones(len(x)), x[:, cols]))
            weights = np.linalg.lstsq(basis[fit], y[fit], rcond=None)[0]
            predictions["refit"][valid] = basis[valid] @ weights
        metrics = {}
        for estimator, pred in predictions.items():
            errors = pred - y
            metrics[estimator + "_mae"] = float(np.abs(errors).mean())
            metrics[estimator + "_r2"] = float(1 - errors @ errors / np.sum((y - y.mean()) ** 2))
        results[law] = metrics
    return results
