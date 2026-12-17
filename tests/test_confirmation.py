import csv
import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rule_lab import confirmation
from rule_lab.design import REPLICATES, Scenario, draw
from rule_lab.formula import IntegerRule
from rule_lab.pipeline import fit


class ConfirmationTests(unittest.TestCase):
    def test_average_matches_explicit_substitutions(self):
        rng = np.random.default_rng(500)
        a, b = rng.normal(size=(2, 100))
        train = np.column_stack((a, a, b, b, -a))
        rule = IntegerRule(5, (0, 2), (7, -3))
        options = confirmation.alternatives(train, rule)
        self.assertEqual(options.groups, ((0, 1), (2, 3)))
        self.assertEqual(options.count, 4)
        self.assertTrue(options.includes(5, {1: 7, 3: -3}))
        self.assertFalse(options.includes(5, {1: 7, 0: -3}))
        self.assertFalse(options.includes(7, {1: 7, 3: -3}))
        test = rng.normal(size=(60, 5))
        predictions = [
            5 + 7 * test[:, i] - 3 * test[:, j] for i, j in itertools.product(*options.groups)
        ]
        np.testing.assert_allclose(options.average(test), np.mean(predictions, axis=0), atol=1e-12)

    def test_overlapping_sets_revert_to_the_single_formula(self):
        x = np.tile(np.arange(20.0)[:, None], (1, 3))
        rule = IntegerRule(0, (0, 1), (3, -1))
        options = confirmation.alternatives(x, rule)
        self.assertEqual(options.count, 1)
        np.testing.assert_allclose(options.average(x), rule.predict(x))

    def test_new_seeds_and_single_training_partition(self):
        self.assertTrue(set(confirmation.TEST_IDS).isdisjoint(range(REPLICATES)))
        scenario = Scenario("held_out", proxy_rho=0.999)
        generated = draw(scenario, 505)
        with patch.object(confirmation, "fit", wraps=fit) as tracked:
            result = confirmation.confirm_one(scenario, 505)
        self.assertEqual(tracked.call_count, 1)
        sample = tracked.call_args.args[0]
        for k in ("x", "clan", "rank", "score"):
            np.testing.assert_array_equal(getattr(sample, k), getattr(generated.sample, k)[:192])
        self.assertEqual(result["ordinary"]["formula_exact"], result["shifted"]["formula_exact"])

    def test_confirmation_differences_and_coverage(self):
        file = Path(__file__).resolve().parents[1] / "results" / "confirmation.csv"
        with file.open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertEqual(int(r["replicates"]), len(confirmation.TEST_IDS))
            self.assertAlmostEqual(
                float(r["centroid_rank_accuracy"]) - float(r["knn_rank_accuracy"]),
                float(r["rank_delta"]),
            )
            self.assertAlmostEqual(
                float(r["average_mae"]) - float(r["formula_mae"]), float(r["mae_delta"])
            )
            self.assertGreaterEqual(float(r["formula_in_set"]), float(r["formula_exact"]))
