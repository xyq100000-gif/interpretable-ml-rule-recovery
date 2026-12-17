"""Shortlist and compare sparse integer rules with a dense ridge baseline."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .clan import Scale
from .folds import Folds

SHORTLIST = 8
CAPS = (0, 1, 2, 3)
PENALTIES = (0.1, 10.0, 100.0, 1000.0)


@dataclass(frozen=True)
class IntegerRule:
    intercept: int
    columns: tuple[int, ...]
    slopes: tuple[int, ...]

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self.columns:
            return np.full(len(x), self.intercept, dtype=float)
        return self.intercept + x[:, self.columns] @ self.slopes


def shortlist(x: np.ndarray, y: np.ndarray) -> tuple[int, ...]:
    """Order by absolute marginal correlation, skipping constants and exact copies."""
    centred = x - x.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    score = np.abs(centred.T @ (y - y.mean()))
    score = np.divide(score, norms, out=np.zeros_like(score), where=norms > 0)
    kept = []
    for col in np.argsort(-score, kind="stable"):
        if norms[col] == 0 or any(np.array_equal(x[:, col], x[:, j]) for j in kept):
            continue
        kept.append(int(col))
        if len(kept) == SHORTLIST:
            break
    return tuple(kept)


def integer_path(x: np.ndarray, y: np.ndarray) -> list[IntegerRule]:
    """Find the lowest training SSE after rounding, for each maximum subset size."""
    pool = shortlist(x, y)
    centred = x - x.mean(axis=0)
    target = y - y.mean()
    rules = []
    best = None
    key = (np.inf,)
    for cap in CAPS:
        for cols in combinations(pool, cap):
            if cols:
                raw = np.linalg.lstsq(centred[:, cols], target, rcond=None)[0]
                slopes = np.rint(raw).astype(int)
                residual = y - x[:, cols] @ slopes
                terms = sorted((c, int(b)) for c, b in zip(cols, slopes) if b)
            else:
                residual, terms = y, []
            intercept = int(np.rint(residual.mean()))
            errors = residual - intercept
            candidate = (float(errors @ errors), len(terms), terms, intercept)
            if candidate < key:
                key = candidate
                best = IntegerRule(
                    intercept,
                    tuple(c for c, _ in terms),
                    tuple(b for _, b in terms),
                )
        rules.append(best)
    return rules


@dataclass(frozen=True)
class RidgeRule:
    scale: Scale
    intercept: float
    coefficients: np.ndarray
    penalty: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + self.scale.apply(x) @ self.coefficients


def ridge_path(
    x: np.ndarray, y: np.ndarray, penalties: tuple[float, ...] = PENALTIES
) -> list[RidgeRule]:
    """Solve on the smaller side of the design matrix using a positive penalty."""
    if min(penalties) <= 0:
        raise ValueError("Ridge penalties must be positive")
    scale = Scale.fit(x)
    z = scale.apply(x)
    mean = float(y.mean())
    target = y - mean
    dual = z.shape[1] > len(z)
    gram = z @ z.T if dual else z.T @ z
    rhs = target if dual else z.T @ target
    identity = np.eye(len(gram))
    rules = []
    for alpha in penalties:
        solution = np.linalg.solve(gram + alpha * identity, rhs)
        beta = z.T @ solution if dual else solution
        rules.append(RidgeRule(scale, mean, beta, alpha))
    return rules


@dataclass(frozen=True)
class FormulaModels:
    integer: IntegerRule
    cap: int
    ridge: RidgeRule


def fit_formula(x: np.ndarray, y: np.ndarray, inner: Folds) -> FormulaModels:
    """Tune only search capacity and ridge penalty. Repeat every screen per partition."""
    loss = np.zeros(len(CAPS))
    ridge_loss = np.zeros(len(PENALTIES))
    for train, valid in inner:
        xv, yv = x[valid], y[valid]
        for i, rule in enumerate(integer_path(x[train], y[train])):
            loss[i] += np.abs(rule.predict(xv) - yv).sum()
        for i, rule in enumerate(ridge_path(x[train], y[train])):
            ridge_loss[i] += np.abs(rule.predict(xv) - yv).sum()
    cap = int(loss.argmin())
    penalty = PENALTIES[int(ridge_loss.argmin())]
    return FormulaModels(
        integer_path(x, y)[cap],
        CAPS[cap],
        ridge_path(x, y, (penalty,))[0],
    )
