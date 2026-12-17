"""Conditional population risk of the fitted integer equations under proxy drift."""
from math import pi, sqrt

import numpy as np

from .design import BASE_SEED, INTERCEPT, REPLICATES, SCENARIOS, SLOPES, draw
from .folds import INNER, OUTER, folds
from .formula import fit_formula

CORRELATIONS = (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99, .995, .999, 1.)


def expected_mae(proxy_energy, rho):
    """Only applies to the family-correct equations with unit normal noise."""
    if not -1 <= rho <= 1 or np.any(np.asarray(proxy_energy) < 0):
        raise ValueError("Invalid correlation or squared coefficient sum")
    return np.sqrt((2 / pi) * (1 + 2 * (1 - rho) * np.asarray(proxy_energy)))


def audit_terms(equation, truth):
    """Reject equations outside the domain of the analytic risk identity."""
    coefficients = dict(zip(equation.columns, equation.slopes))
    expected = dict(zip(truth.signals[6:8], SLOPES))
    merged = {}
    for col, b in coefficients.items():
        key = truth.original(col)
        merged[key] = merged.get(key, 0) + b
    merged = {k: v for k, v in merged.items() if v}
    if merged != expected or equation.intercept != INTERCEPT:
        raise ValueError("The family identity fails. Use a general residual formula.")
    energy = sum(coefficients.get(j, 0)**2 for j in truth.proxies)
    missing = len(set(expected) - set(coefficients))
    extra = len(set(coefficients) - set(expected))
    return int(energy), missing, extra


def curves():
    grid, histogram = [], []
    for scenario in (s for s in SCENARIOS if s.name in ("proxy", "copies")):
        info = []
        for rep in range(REPLICATES):
            d = draw(scenario, rep)
            seed = BASE_SEED + rep * 10
            for i, (tr, _) in enumerate(folds(d.sample.clan, OUTER, seed)):
                data = d.sample.take(tr)
                cv = folds(data.clan, INNER, seed+i+1)
                equation = fit_formula(data.x, data.score, cv).integer
                info.append(audit_terms(equation, d.truth))
        stats, freq = np.unique(np.array(info), axis=0, return_counts=True)
        for (energy, missing, extra), count in zip(stats, freq):
            histogram.append(dict(scenario=scenario.name, energy=int(energy),
                                  missing=int(missing), extra=int(extra), fits=int(count)))
        v = np.array([t[0] for t in info]).reshape(REPLICATES, OUTER)
        for rho in CORRELATIONS:
            means = expected_mae(v, rho).mean(axis=1)
            grid.append(dict(scenario=scenario.name, rho=rho,
                             expected_mae=float(means.mean()),
                             mcse=float(means.std(ddof=1)/sqrt(len(means)))))
    return grid, histogram
