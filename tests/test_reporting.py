import csv
import math
import unittest
from pathlib import Path

import numpy as np

from reproduce import manifest, verify
from rule_lab.design import N, REPLICATES, SCENARIOS
from rule_lab.folds import OUTER
from rule_lab.report import estimate

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ReportingTests(unittest.TestCase):
    def test_mcse_uses_dataset_replicates(self):
        result = estimate(np.array([1, 2, 3]))
        self.assertEqual(result["mean"], 2)
        self.assertAlmostEqual(result["mcse"], 1 / math.sqrt(3))
        self.assertAlmostEqual(result["ci_high"] - 2, 2 - result["ci_low"])
        with self.assertRaises(ValueError):
            estimate(np.array([1]))

    def test_checksums(self):
        verify(RESULTS)
        self.assertNotEqual(manifest({"a": b"1"}), manifest({"a": b"2"}))

    def test_counting_units_and_cascade_identities(self):
        summary = {r["scenario"]: r for r in rows("summary")}
        self.assertEqual(set(summary), {s.name for s in SCENARIOS if not s.null})
        for row in rows("cascade"):
            s = summary[row["scenario"]]
            n = N * REPLICATES
            self.assertEqual(int(row["rows"]), n)
            count = sum(int(row[k]) for k in ("lost", "rescued", "both_correct", "both_wrong"))
            self.assertEqual(count, int(row["wrong_route"]))
            self.assertAlmostEqual((int(row["lost"]) - int(row["rescued"])) / n, float(row["gap"]))
            self.assertAlmostEqual(
                float(s["rank_given_clan"]) - float(s["rank_accuracy"]), float(row["gap"])
            )
            self.assertAlmostEqual(1 - count / n, float(s["clan_accuracy"]))
        for row in rows("joint"):
            self.assertEqual(int(row["fits"]), REPLICATES * OUTER)
            self.assertLessEqual(int(row["high_wrong_support"]), int(row["high_wrong_formula"]))
            self.assertLessEqual(int(row["high_wrong_formula"]), int(row["high_r2"]))

    def test_same_rows_and_paired_contrasts(self):
        summary = {r["scenario"]: r for r in rows("summary")}
        for row in rows("contrasts"):
            a = float(summary[row["scenario"]][row["metric"]])
            b = float(summary[row["reference_scenario"]][row["reference_metric"]])
            self.assertAlmostEqual(a - b, float(row["delta"]))
        for row in rows("transport"):
            ordinary = float(summary[row["scenario"]][row["metric"]])
            self.assertAlmostEqual(ordinary, float(row["ordinary"]))
            self.assertAlmostEqual(float(row["shifted"]) - ordinary, float(row["delta"]))

    def test_leakage_controls_reconcile(self):
        table = rows("leakage")
        scores = {(r["scenario"], r["protocol"]): float(r["accuracy"]) for r in table}
        self.assertEqual(len(scores), len(SCENARIOS) * 7)
        for row in table:
            for reference in ("nested", "local_k9"):
                base = scores[row["scenario"], reference]
                self.assertAlmostEqual(float(row["accuracy"]) - base, float(row["vs_" + reference]))
