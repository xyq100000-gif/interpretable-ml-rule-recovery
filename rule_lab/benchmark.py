"""Out-of-fold prediction, paired perturbations and scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clan import fit_clan
from .design import BASE_SEED, Sample, Scenario, Truth, draw
from .folds import INNER, OUTER, Folds, folds
from .leakage import audit
from .pipeline import fit
from .structure import example, recovery

HIGH_R2 = 0.95


@dataclass(frozen=True)
class Assessment:
    metrics: dict[str, float]
    cascade: dict[str, int]
    shifted: dict[str, float]
    example: dict
    joint: dict[str, int]


@dataclass(frozen=True)
class Run:
    replicate: int
    scenario: str
    assessment: Assessment | None
    leakage: dict[str, float]


def prediction_metrics(sample: Sample, guesses: dict[str, np.ndarray]) -> dict[str, float]:
    metrics = {}
    for key in ("clan", "plain", "centroid", "majority"):
        metrics[key + "_accuracy"] = float(np.mean(guesses[key] == sample.clan))
    for key in ("rank", "tree"):
        metrics[key + "_accuracy"] = float(np.mean(guesses[key] == sample.rank))
    metrics["rank_given_clan"] = float(np.mean(guesses["known"] == sample.rank))
    total = float(np.sum((sample.score - sample.score.mean()) ** 2))
    if total <= 0:
        raise ValueError("R squared needs a nonconstant response")
    for key in ("formula", "ridge", "mean"):
        errors = guesses[key] - sample.score
        metrics[key + "_mae"] = float(np.mean(np.abs(errors)))
        if key != "mean":
            metrics[key + "_r2"] = float(1 - errors @ errors / total)
    return metrics


def cascade_counts(sample: Sample, guesses: dict[str, np.ndarray]) -> dict[str, int]:
    wrong = guesses["clan"] != sample.clan
    known = guesses["known"] == sample.rank
    routed = guesses["rank"] == sample.rank
    if np.any((known != routed) & ~wrong):
        raise RuntimeError("The rank prediction changed on a correct route")
    return {
        "rows": len(sample.x),
        "wrong_route": int(wrong.sum()),
        "lost": int((wrong & known & ~routed).sum()),
        "rescued": int((wrong & ~known & routed).sum()),
        "both_correct": int((wrong & known & routed).sum()),
        "both_wrong": int((wrong & ~known & ~routed).sum()),
    }


def assess(
    sample: Sample,
    outer: Folds,
    seed: int,
    truth: Truth | None = None,
    shifted_x: np.ndarray | None = None,
    show_example: bool = False,
) -> Assessment:
    """Fit on each outer training partition and score each held-out row once."""
    n = len(sample.x)
    seen = np.zeros(n, dtype=bool)
    original, shifted, illustration = {}, {}, {}
    hits = []
    joint = dict(fits=0, high_r2=0, high_wrong_support=0, high_wrong_formula=0, high_family_exact=0)
    for i, (train, valid) in enumerate(outer):
        if not np.array_equal(np.sort(np.r_[train, valid]), np.arange(n)) or seen[valid].any():
            raise ValueError("Folds must be disjoint partitions with unique held-out rows")
        seen[valid] = True
        model = fit(sample.take(train), seed + i)
        for features, collector in ((sample.x, original), (shifted_x, shifted)):
            if features is None:
                continue
            query = features[valid]
            guesses = model.predict(query)
            # This diagnostic is never an input to any deployed prediction.
            guesses["known"] = model.rank.predict(query, sample.clan[valid])
            for key, vector in guesses.items():
                if key not in collector:
                    collector[key] = np.empty(n, dtype=vector.dtype)
                collector[key][valid] = vector
        if truth is not None:
            structural = recovery(model, truth)
            hits.append(structural)
            joint["fits"] += 1
            y = sample.score[valid]
            sse = np.sum((original["formula"][valid] - y) ** 2)
            tss = np.sum((y - y.mean()) ** 2)
            if tss > 0 and 1 - sse / tss >= HIGH_R2:
                joint["high_r2"] += 1
                joint["high_wrong_support"] += int(not structural["formula_support_hit"])
                joint["high_wrong_formula"] += int(not structural["formula_exact"])
                joint["high_family_exact"] += int(structural["formula_family_exact"])
            if show_example and i == 0:
                illustration = example(model, truth)
    if not seen.all():
        raise ValueError("Some rows were never evaluated")
    metrics = prediction_metrics(sample, original)
    if hits:
        metrics.update({k: float(np.mean([h[k] for h in hits])) for k in hits[0]})
    return Assessment(
        metrics,
        cascade_counts(sample, original),
        prediction_metrics(sample, shifted) if shifted else {},
        illustration,
        joint,
    )


def run_one(scenario: Scenario, replicate: int) -> Run:
    generated = draw(scenario, replicate)
    data = generated.sample
    seed = BASE_SEED + 10 * replicate
    outer = folds(data.clan, OUTER, seed)
    if scenario.null:
        correct = 0
        for i, (train, valid) in enumerate(outer):
            sub = data.take(train)
            inner = folds(sub.clan, INNER, seed + i + 1)
            model = fit_clan(sub.x, sub.clan, inner, guard=False)
            correct += int((model.predict(data.x[valid]) == data.clan[valid]).sum())
        assessment = None
        nested = correct / len(data.x)
    else:
        assessment = assess(
            data,
            outer,
            seed + 1,
            generated.truth,
            generated.shifted_x,
            show_example=(replicate == 0),
        )
        nested = assessment.metrics["plain_accuracy"]
    # Run deliberate leakage last. Its outputs never go back into the estimator.
    diagnostics = {"nested": nested, **audit(data.x, data.clan, outer)}
    return Run(replicate, scenario.name, assessment, diagnostics)
