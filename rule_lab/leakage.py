"""Intentionally invalid diagnostics. Never imported by the fitting code."""

from __future__ import annotations

import numpy as np

from .clan import K_GRID, Scale, select_pair, votes
from .folds import Folds

FIXED_K = 9


def audit(x: np.ndarray, clan: np.ndarray, outer: Folds) -> dict[str, float]:
    """Use the same held-out rows for all ablations of unguarded kNN."""
    global_pair = select_pair(x, clan, guard=False)
    counts = {
        name: np.zeros(len(K_GRID), dtype=int)
        for name in ("local", "global_scale", "global_screen", "global_both")
    }
    for fit, valid in outer:
        local_pair = select_pair(x[fit], clan[fit], guard=False)
        for name, pair, scale_rows in (
            ("local", local_pair, x[fit]),
            ("global_scale", local_pair, x),
            ("global_screen", global_pair, x[fit]),
            ("global_both", global_pair, x),
        ):
            scale = Scale.fit(scale_rows[:, pair])
            projected = scale.apply(x[:, pair])
            guesses = votes(projected[fit], clan[fit], projected[valid])
            counts[name] += (guesses == clan[valid, None]).sum(axis=0)
    at = K_GRID.index(FIXED_K)
    results = {f"{k}_k9": float(v[at] / len(clan)) for k, v in counts.items()}
    # These two select k using the same pooled rows on which they report accuracy.
    results["local_reuse_k"] = float(counts["local"].max() / len(clan))
    results["global_reuse_k"] = float(counts["global_both"].max() / len(clan))
    return results
