"""Compare learned rules with the generating mechanism after fitting."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .design import CUTS, CUT_TOLERANCE, DIRECTIONS, INTERCEPT, SLOPES, Truth
from .pipeline import Fitted


def recovery(model: Fitted, truth: Truth) -> dict[str, float]:
    signals = truth.signals
    guarded = model.guarded.pair
    rank_hits, family_hits, cut_hits = [], [], []
    for c, rule in model.rank.rules.items():
        feature = signals[2 + c]
        orientation = rule.direction == DIRECTIONS[c]
        hit = orientation and rule.column == feature
        rank_hits.append(hit)
        family_hits.append(orientation and truth.original(rule.column) == feature)
        cut_hits.append(hit and np.max(np.abs(np.asarray(rule.cuts) - CUTS[c])) <= CUT_TOLERANCE)
    expected = dict(zip(signals[6:8], SLOPES))
    equation = model.score.integer
    terms = dict(zip(equation.columns, equation.slopes))
    grouped = Counter()
    for col, weight in terms.items():
        grouped[truth.original(col)] += weight
    family = {col: weight for col, weight in grouped.items() if weight}
    offset = equation.intercept == INTERCEPT
    return {
        "clan_pair_hit": float(set(guarded) == set(signals[:2])),
        "plain_pair_hit": float(set(model.plain.pair) == set(signals[:2])),
        "clan_family_hit": float(set(map(truth.original, guarded)) == set(signals[:2])),
        "rank_rule_hit": float(np.mean(rank_hits)),
        "rank_family_hit": float(np.mean(family_hits)),
        "rank_cut_hit": float(np.mean(cut_hits)),
        "formula_support_hit": float(set(terms) == set(expected)),
        "formula_exact": float(offset and terms == expected),
        "formula_family_exact": float(offset and family == expected),
    }


def example(model: Fitted, truth: Truth) -> dict:
    """Show one preselected synthetic fit without serialising any observation."""

    def name(col):
        return None if col is None else f"x{col + 1:03d}"

    def equation(intercept, cols, weights):
        return {"intercept": intercept, "coefficients": dict(zip(map(name, cols), weights))}

    ranks = []
    for c, rule in model.rank.rules.items():
        ranks.append(
            {
                "clan": c,
                "true": {
                    "feature": name(truth.signals[2 + c]),
                    "direction": DIRECTIONS[c],
                    "cuts": CUTS[c],
                },
                "estimated": {
                    "feature": name(rule.column),
                    "direction": rule.direction,
                    "cuts": None if rule.cuts is None else [round(t, 6) for t in rule.cuts],
                },
            }
        )
    score = model.score.integer
    return {
        "proxy_to_original": dict(zip(map(name, truth.proxies), map(name, truth.signals))),
        "clan": {
            "true": list(map(name, truth.signals[:2])),
            "plain": list(map(name, model.plain.pair)),
            "guarded": list(map(name, model.guarded.pair)),
            "plain_k": model.plain.k,
            "guarded_k": model.guarded.k,
        },
        "rank": ranks,
        "formula": {
            "true": equation(INTERCEPT, truth.signals[6:8], SLOPES),
            "estimated": equation(score.intercept, score.columns, score.slopes),
            "selected_cap": model.score.cap,
            "ridge_penalty": model.score.ridge.penalty,
        },
    }
