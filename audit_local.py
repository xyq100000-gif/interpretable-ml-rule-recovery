"""Optional aggregate replay for a separately held historical dataset.

Run with an authorised local CSV. No rows, fitted rules or predictions are written.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from threadpoolctl import threadpool_limits

from rule_lab.benchmark import assess
from rule_lab.clan import K_GRID, Scale, select_pair, votes
from rule_lab.design import Sample
from rule_lab.folds import Folds
from rule_lab.leakage import audit


def load(path: Path) -> Sample:
    outcomes = ("clan", "rank", "prowess")
    missing = {"", "na", "nan"}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = [
            k
            for k in reader.fieldnames
            if k not in outcomes and not k.lower().startswith("unnamed")
        ]
        labelled = [r for r in reader if all(r[k].strip().lower() not in missing for k in outcomes)]
    if len(labelled) != 250 or len(columns) != 10:
        raise ValueError("Expected the original 250 labelled cases and 10 numeric columns")
    _, clan = np.unique([r["clan"] for r in labelled], return_inverse=True)
    x = np.asarray([[float(r[k]) for k in columns] for r in labelled])
    rank = np.asarray([float(r["rank"]) for r in labelled])
    score = np.asarray([float(r["prowess"]) for r in labelled])
    if not np.isin(rank, (0, 1, 2)).all() or len(np.unique(clan)) != 4:
        raise ValueError("Unexpected label encoding")
    return Sample(x, clan, rank.astype(int), score)


def original_folds(clan: np.ndarray, seed: int) -> Folds:
    """Match the earlier per-class shuffle followed by five slices."""
    generator = np.random.RandomState(seed)
    slices = [
        np.array_split(generator.permutation(np.flatnonzero(clan == label)), 5)
        for label in np.unique(clan)
    ]
    folds = [np.concatenate(groups) for groups in zip(*slices)]
    return tuple((np.concatenate(folds[:i] + folds[i + 1 :]), held) for i, held in enumerate(folds))


def replay(data: Sample) -> dict:
    # Invalid historical protocol. These globally fitted quantities are used only here.
    pair = select_pair(data.x, data.clan, guard=False)
    x = data.x[:, pair]
    standardised = Scale.fit(x).apply(x)
    correct = np.zeros(len(K_GRID), dtype=int)
    runs = []
    ablations = []
    repeats = 5
    for seed in range(repeats):
        outer = original_folds(data.clan, seed)
        for train, valid in outer:
            guesses = votes(standardised[train], data.clan[train], standardised[valid])
            correct += (guesses == data.clan[valid, None]).sum(axis=0)
        # assess() refits the complete pipeline without global information.
        runs.append(assess(data, outer, 71174 + seed * 10))
        ablations.append(audit(data.x, data.clan, outer))
    index = int(correct.argmax())
    return {
        "labelled_cases": len(data.x),
        "repeats": repeats,
        "legacy_k": K_GRID[index],
        "legacy_reused_accuracy": float(correct[index] / (len(data.x) * repeats)),
        "fixed_k9": {
            k: round(float(np.mean([a[k] for a in ablations])), 8)
            for k in ablations[0]
            if k.endswith("_k9")
        },
        "nested": {
            k: round(float(np.mean([run.metrics[k] for run in runs])), 8) for k in runs[0].metrics
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Separately held historical file")
    with threadpool_limits(limits=1):
        result = replay(load(parser.parse_args().csv))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
