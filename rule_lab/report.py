"""Tabulate paired experiments. The independent unit for uncertainty is a dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import t

from .benchmark import HIGH_R2, Run, run_one
from .clan import K_GRID, MAX_CORRELATION
from .design import (
    BASE_SEED,
    CUTS,
    CUT_TOLERANCE,
    DIRECTIONS,
    INTERCEPT,
    N,
    SCENARIOS,
    SLOPES,
)
from .folds import INNER, OUTER
from .formula import CAPS, PENALTIES, SHORTLIST
from .sensitivity import PROFILES, SHIFTED_INTERCEPT, sensitivity


@dataclass(frozen=True)
class Trial:
    replicate: int
    runs: dict[str, Run]
    sensitivity: dict[str, dict[str, float]]


def trial(replicate: int) -> Trial:
    runs = {s.name: run_one(s, replicate) for s in SCENARIOS}
    stress = sensitivity(replicate)
    reference = runs["reference"].assessment.metrics
    for key in ("mae", "r2"):
        if abs(reference["formula_" + key] - stress["integer"]["integer_" + key]) > 1e-12:
            raise RuntimeError("Reference estimates do not match the sensitivity control")
    return Trial(replicate, runs, stress)


@lru_cache
def critical(n: int) -> float:
    return float(t.ppf(0.975, n - 1))


def estimate(values: np.ndarray, name: str = "mean", prefix: str = "") -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Expected at least two finite replicate estimates")
    mean = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(len(v)))
    margin = critical(len(v)) * se
    return {
        name: mean,
        prefix + "mcse": se,
        prefix + "ci_low": mean - margin,
        prefix + "ci_high": mean + margin,
    }


def _leakage(rows: list[Run], p: int) -> list[dict]:
    scores = {key: np.array([r.leakage[key] for r in rows]) for key in rows[0].leakage}
    return [
        {
            "scenario": rows[0].scenario,
            "p": p,
            "protocol": name,
            **estimate(values, "accuracy"),
            **estimate(values - scores["nested"], "vs_nested", "vs_nested_"),
            **estimate(values - scores["local_k9"], "vs_local_k9", "vs_local_k9_"),
        }
        for name, values in scores.items()
    ]


def _sensitivity(trials: list[Trial]) -> list[dict]:
    table = []
    for name, row in trials[0].sensitivity.items():
        data = {k: np.array([t.sensitivity[name][k] for t in trials]) for k in row}
        table.append(
            {
                "law": name,
                **{k: float(v.mean()) for k, v in data.items()},
                **estimate(data["integer_mae"] - data["ridge_mae"], "vs_ridge_mae", "vs_ridge_"),
                **estimate(data["integer_mae"] - data["refit_mae"], "vs_refit_mae", "vs_refit_"),
            }
        )
    return table


def _contrasts(series: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    contrasts = []

    def compare(a, metric, b, other):
        contrasts.append(
            {
                "scenario": a,
                "metric": metric,
                "reference_scenario": b,
                "reference_metric": other,
                **estimate(series[a][metric] - series[b][other], "delta"),
            }
        )

    for scenario in series:
        for a, b in (
            ("clan_accuracy", "plain_accuracy"),
            ("clan_accuracy", "centroid_accuracy"),
            ("rank_accuracy", "tree_accuracy"),
            ("rank_given_clan", "rank_accuracy"),
            ("formula_mae", "ridge_mae"),
        ):
            compare(scenario, a, scenario, b)
    for a, b in (
        ("wide", "reference"),
        ("noise", "reference"),
        ("wide_noise", "noise"),
        ("proxy", "reference"),
        ("copies", "reference"),
    ):
        for metric in (
            "clan_accuracy",
            "clan_pair_hit",
            "rank_accuracy",
            "rank_cut_hit",
            "formula_r2",
            "formula_exact",
        ):
            compare(a, metric, b, metric)
    return contrasts


def _design(replicates: list[int]) -> dict:
    return {
        "seed": BASE_SEED,
        "replicate_ids": replicates,
        "rows_per_dataset": N,
        "scenarios": [asdict(s) for s in SCENARIOS],
        "outer_folds": OUTER,
        "inner_folds": INNER,
        "k_grid": K_GRID,
        "redundancy_threshold": MAX_CORRELATION,
        "rank_directions": DIRECTIONS,
        "rank_cuts": CUTS,
        "cut_tolerance": CUT_TOLERANCE,
        "intercept": INTERCEPT,
        "slopes": SLOPES,
        "shortlist": SHORTLIST,
        "subset_size_caps": CAPS,
        "ridge_penalties": PENALTIES,
        "high_r2_threshold": HIGH_R2,
        "sensitivity_direction_vectors": PROFILES,
        "sensitivity_intercept": SHIFTED_INTERCEPT,
    }


def tabulate(trials: list[Trial]) -> dict[str, list[dict] | dict]:
    ids = [run.replicate for run in trials]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Expected independent, distinct dataset replicates")
    series, examples = {}, {}
    report = {
        name: []
        for name in (
            "summary",
            "uncertainty",
            "leakage",
            "cascade",
            "joint",
            "transport",
        )
    }
    for scenario in SCENARIOS:
        key = scenario.name
        rows = [t.runs[key] for t in trials]
        if [r.replicate for r in rows] != ids or any(r.scenario != key for r in rows):
            raise ValueError("Mismatched replicate or scenario pairing")
        report["leakage"].extend(_leakage(rows, scenario.p))
        if scenario.null:
            continue
        models = [r.assessment for r in rows]
        metrics = {k: np.array([m.metrics[k] for m in models]) for k in models[0].metrics}
        series[key] = metrics
        report["summary"].append(
            {
                "scenario": key,
                "p": scenario.p,
                "n": N,
                "replicates": len(ids),
                "outer_fits": len(ids) * OUTER,
                **{k: float(v.mean()) for k, v in metrics.items()},
            }
        )
        report["uncertainty"].extend(
            {"scenario": key, "metric": metric, **estimate(values)}
            for metric, values in metrics.items()
        )

        counts = {k: sum(m.cascade[k] for m in models) for k in models[0].cascade}
        report["cascade"].append(
            {
                "scenario": key,
                **counts,
                **estimate(metrics["rank_given_clan"] - metrics["rank_accuracy"], "gap"),
            }
        )
        joint = {k: sum(m.joint[k] for m in models) for k in models[0].joint}
        report["joint"].append({"scenario": key, **joint})

        for metric in models[0].shifted:
            if metric in ("majority_accuracy", "mean_mae"):
                continue
            shifted = np.array([m.shifted[metric] for m in models])
            original = metrics[metric]
            report["transport"].append(
                {
                    "scenario": key,
                    "metric": metric,
                    "ordinary": float(original.mean()),
                    "shifted": float(shifted.mean()),
                    **estimate(shifted - original, "delta"),
                }
            )
        for model in models:
            if model.example:
                examples[key] = model.example
    report["contrasts"] = _contrasts(series)
    report["sensitivity"] = _sensitivity(trials)
    report["design"] = _design(ids)
    report["examples"] = {"replicate": 0, "outer_fold": 0, "fits": examples}
    return report
