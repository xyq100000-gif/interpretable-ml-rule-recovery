import csv
import unittest
from math import pi, sqrt
from pathlib import Path

import numpy as np

from rule_lab.design import SCENARIOS, draw
from rule_lab.formula import IntegerRule
from rule_lab.risk import audit_terms, expected_mae


class RiskTests(unittest.TestCase):
    def test_limit_cases(self):
        self.assertAlmostEqual(float(expected_mae(0, .12)), sqrt(2/pi))
        self.assertAlmostEqual(float(expected_mae(58, 1.0)), sqrt(2/pi))
        with self.assertRaises(ValueError):
            expected_mae(1, 1.01)
        with self.assertRaises(ValueError):
            expected_mae(-1, .8)

    def test_wrong_intercept_refused(self):
        data = draw(next(s for s in SCENARIOS if s.name == "proxy"), 0)
        with self.assertRaises(ValueError):
            audit_terms(IntegerRule(5, data.truth.signals[6:8], (7, -3)), data.truth)

    def test_independent_gaussian_integral(self):
        rng = np.random.default_rng(7281)
        z, u, epsilon = rng.standard_normal((3, 200000))
        for rho in (0., .8, .999, 1.):
            replica = rho * z + sqrt(1-rho**2) * u
            loss = abs(7 * (replica-z) - epsilon)
            self.assertLess(abs(loss.mean() - expected_mae(49, rho)),
                            5 * loss.std() / sqrt(len(loss)))

    def test_recover_every_row_from_histogram(self):
        folder = Path(__file__).resolve().parents[1]/"results"
        with (folder/"support.csv").open() as f:
            hist = list(csv.DictReader(f))
        with (folder/"risk.csv").open() as f:
            grid = list(csv.DictReader(f))
        with (folder/"joint.csv").open() as f:
            joint = {r["scenario"]: r for r in csv.DictReader(f)}
        for row in grid:
            h = [r for r in hist if r["scenario"] == row["scenario"]]
            ref = joint[row["scenario"]]
            self.assertEqual(sum(int(r["fits"]) for r in h), int(ref["fits"]))
            off = sum(int(r["fits"]) for r in h if int(r["missing"]) or int(r["extra"]))
            self.assertEqual(off, int(ref["high_wrong_support"]))
            val = sum(int(r["fits"])*sqrt(2/pi*(1+2*(1-float(row["rho"]))*int(r["energy"])))
                      for r in h)/int(ref["fits"])
            self.assertAlmostEqual(val, float(row["expected_mae"]), places=7)

